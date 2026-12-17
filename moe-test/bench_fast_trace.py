"""Fast 1-node (EP=8, E=72) / 2-node (EP=16, E=144) / 8-node (EP=64, E=576) TileLang Stage 4 bench
+ 32-core in-kernel cycle waterfall tracer + Ascend PyTorch Profiler (torch_npu.profiler.profile) timeline collector.
"""

import argparse
import json
import os
import re
import socket
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg
from deep_gemm.testing import bench_msprof
import stage4_8card_smoke_and_bench as baseline
import tilelang_mega_moe_stage4 as s4

T, H, I, K, SH = 96, 7168, 3072, 8, 1
LOCAL_EXPERTS = 9
CLAMP, EPS = 7.0, 1e-6
WORK_KEYS = ("in_x", "in_x_sf", "r_l1_x", "r_l1_sf", "r_l2_x", "r_l2_sf",
             "r_out", "sh_l2_x", "sh_l2_sf", "sh_out")
PMU_KEYS = ("aic_mad", "aic_mte2", "aic_mte1", "aic_fixpipe",
            "aiv_vec", "aiv_mte2", "aiv_mte3")


def sync():
    torch.npu.synchronize()
    dist.barrier()


def emit(name, result):
    if dist.get_rank() == 0:
        print(f"RESULT {name} {json.dumps(result, sort_keys=True)}", flush=True)


def bit_neq(a, b):
    return int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))


def numeric(a, b):
    a = a.cpu().double().flatten()
    b = b.cpu().double().flatten()
    return {"cos": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
            "rel_l2": float(torch.linalg.vector_norm(a - b) / b.norm().clamp_min(1e-12)),
            "max_abs": float((a - b).abs().max())}


def fp32_reference(rank, ep, inputs, routed, shared, rms):
    x, sf, index, weights = inputs
    if rank == 0:
        sx = baseline._dequant_mxfp8(x[:16], sf[:16]).contiguous()
        idx, weight = index[:16].contiguous(), weights[:16].contiguous()
    else:
        sx = torch.empty((16, H), dtype=torch.float32, device="npu")
        idx = torch.empty((16, K), dtype=torch.int64, device="npu")
        weight = torch.empty((16, K), dtype=torch.float32, device="npu")
    for tensor in (sx, idx, weight):
        dist.broadcast(tensor, src=0)
    partial = torch.zeros_like(sx)
    first = rank * LOCAL_EXPERTS
    touched = set(idx[(idx >= first) & (idx < first + LOCAL_EXPERTS)].cpu().tolist())
    for expert in sorted(touched):
        slot = expert - first
        w1, w2 = (baseline._dequant_mxfp4(data[slot], scale[slot]) for data, scale in routed)
        tokens, routes = torch.where(idx == expert)
        gate, up = (sx[tokens] @ w1.T).chunk(2, dim=-1)
        gate = gate.clamp(max=CLAMP)
        up = up.clamp(min=-CLAMP, max=CLAMP)
        mid = gate * gate.sigmoid() * up * weight[tokens, routes, None]
        partial.index_add_(0, tokens, mid @ w2.T)
    dist.reduce(partial, dst=0)
    if rank == 0:
        w1, w2 = (baseline._dequant_mxfp8(*weight_pair) for weight_pair in shared)
        gate, up = (sx @ w1.T).chunk(2, dim=-1)
        gate = gate.clamp(max=CLAMP)
        up = up.clamp(min=-CLAMP, max=CLAMP)
        combined = partial + (gate * gate.sigmoid() * up) @ w2.T
        return combined * torch.rsqrt(combined.square().mean(-1, keepdim=True) + EPS) * rms.float()


def summarize_trace(trace_u64, prof_us):
    # trace_u64: shape (cores, 24) uint64
    t = trace_u64.cpu().numpy()
    nz_starts = [int(x) for col in (0, 12, 17) for x in t[:, col] if int(x) > 0]
    nz_ends = [int(x) for col in (8, 16, 23) for x in t[:, col] if int(x) > 0]
    t0 = min(nz_starts) if nz_starts else 0
    t_end = max(nz_ends) if nz_ends else t0 + 1
    total_cyc = max(1, t_end - t0)
    cyc_per_us = total_cyc / prof_us if prof_us > 0 else 50.0

    def to_us(arr):
        v = [float(x - t0) / cyc_per_us for x in arr if int(x) > t0]
        if not v:
            return {"min": -1.0, "med": -1.0, "max": -1.0}
        v.sort()
        return {"min": round(v[0], 2), "med": round(v[len(v) // 2], 2), "max": round(v[-1], 2)}

    def diff_us(b_arr, a_arr):
        v = [float(int(b) - int(a)) / cyc_per_us for a, b in zip(a_arr, b_arr) if int(a) > 0 and int(b) >= int(a)]
        if not v:
            return {"min": -1.0, "med": -1.0, "max": -1.0}
        v.sort()
        return {"min": round(v[0], 2), "med": round(v[len(v) // 2], 2), "max": round(v[-1], 2)}

    return {
        "prof_us": round(prof_us, 2),
        "total_cyc": total_cyc,
        "est_cyc_per_us": round(cyc_per_us, 3),
        "aic_t0": to_us(t[:, 0]),
        "aic_sh_l1_end": to_us(t[:, 1]),
        "aic_meta_ready": to_us(t[:, 2]),
        "aic_l1_first_start": to_us(t[:, 3]),
        "aic_l1_first_done": to_us(t[:, 10]),
        "aic_l1_second_done": to_us(t[:, 11]),
        "aic_l2_first_start": to_us(t[:, 4]),
        "aic_sh_l2_first_start": to_us(t[:, 5]),
        "aic_all_gemm_end": to_us(t[:, 6]),
        "aic_cleanup_ready": to_us(t[:, 7]),
        "aic_cleanup_end": to_us(t[:, 8]),
        "aic_tasks_min_max": [int(t[:, 9].min()), int(t[:, 9].max())],
        "dur_aic_meta_wait": diff_us(t[:, 2], t[:, 1]),
        "dur_aic_l1_task0_incl_wait": diff_us(t[:, 10], t[:, 3]),
        "dur_aic_l1_task1_steady": diff_us(t[:, 11], t[:, 10]),
        "dur_aic_post_gemm_idle": diff_us(t[:, 7], t[:, 6]),
        "dur_aic_cleanup_work": diff_us(t[:, 8], t[:, 7]),
        "aiv0_t0": to_us(t[:, 12]),
        "aiv0_meta_end": to_us(t[:, 13]),
        "aiv0_prefetch_end": to_us(t[:, 14]),
        "aiv0_reduce_end": to_us(t[:, 15]),
        "aiv0_end": to_us(t[:, 16]),
        "aiv1_t0": to_us(t[:, 17]),
        "aiv1_pull_done": to_us(t[:, 18]),
        "aiv1_push_done": to_us(t[:, 19]),
        "aiv1_loop_done": to_us(t[:, 20]),
        "aiv1_submit_done": to_us(t[:, 21]),
        "aiv1_reduce_end": to_us(t[:, 22]),
        "aiv1_end": to_us(t[:, 23]),
        "slowest_aiv0_reduce_cores": sorted(
            [(int(c), round(float(int(t[c, 15]) - t0) / cyc_per_us, 2)) for c in range(t.shape[0]) if int(t[c, 15]) > t0],
            key=lambda x: -x[1])[:6],
        "slowest_aiv1_reduce_cores": sorted(
            [(int(c), round(float(int(t[c, 22]) - t0) / cyc_per_us, 2)) for c in range(t.shape[0]) if int(t[c, 22]) > t0],
            key=lambda x: -x[1])[:6],
    }


def _parse_prof_ranks(spec: str, ep: int) -> set[int]:
    spec = (spec or "all").strip().lower()
    if spec in ("all", "*"):
        return set(range(ep))
    ranks = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            ranks.update(range(int(lo), int(hi) + 1))
        else:
            ranks.add(int(part))
    return ranks


def run_torch_npu_profiler(args, rank, ep, launch_tl_fn, launch_ac_fn, bench_out, ac_out, stats):
    """Collect Ascend PyTorch Profiler timeline (ref: CANN atlasprofiling_16_0033.html)."""
    selected_ranks = _parse_prof_ranks(args.prof_ranks, ep)
    do_prof = rank in selected_ranks
    total_steps = (args.prof_wait + args.prof_warmup + args.prof_active) * args.prof_repeat
    use_mstx = bool(args.prof_mstx) and hasattr(torch_npu.npu, "mstx")
    use_barrier = bool(args.prof_barrier)

    def _run_one_step(step_idx: int):
        if use_barrier:
            sync()
        stream = torch.npu.current_stream()
        if use_mstx and do_prof:
            rid = torch_npu.npu.mstx.range_start(f"tl_mega_moe_step{step_idx}", stream)
            launch_tl_fn()
            torch_npu.npu.mstx.range_end(rid)
        else:
            launch_tl_fn()
        if launch_ac_fn is not None:
            if use_barrier:
                sync()
            if use_mstx and do_prof:
                rid_ac = torch_npu.npu.mstx.range_start(f"ac_mega_moe_step{step_idx}", stream)
                launch_ac_fn()
                torch_npu.npu.mstx.range_end(rid_ac)
            else:
                launch_ac_fn()
        torch.npu.synchronize()

    if not do_prof:
        sync()
        for step_idx in range(total_steps):
            _run_one_step(step_idx)
        sync()
        return

    prof_dir = Path(args.torch_prof_dir)
    prof_dir.mkdir(parents=True, exist_ok=True)

    p = torch_npu.profiler
    level_map = {
        "Level_none": p.ProfilerLevel.Level_none,
        "Level0": p.ProfilerLevel.Level0,
        "Level1": p.ProfilerLevel.Level1,
        "Level2": p.ProfilerLevel.Level2,
    }
    metrics_map = {
        "AiCoreNone": p.AiCMetrics.AiCoreNone,
        "PipeUtilization": p.AiCMetrics.PipeUtilization,
        "ArithmeticUtilization": p.AiCMetrics.ArithmeticUtilization,
        "Memory": p.AiCMetrics.Memory,
        "MemoryL0": p.AiCMetrics.MemoryL0,
        "MemoryUB": p.AiCMetrics.MemoryUB,
        "ResourceConflictRatio": p.AiCMetrics.ResourceConflictRatio,
        "L2Cache": p.AiCMetrics.L2Cache,
    }
    export_spec = args.prof_export_type.strip().lower()
    if export_spec == "text":
        export_types = [p.ExportType.Text]
    elif export_spec == "db":
        export_types = [p.ExportType.Db]
    else:
        export_types = [p.ExportType.Text, p.ExportType.Db]

    experimental_config = p._ExperimentalConfig(
        export_type=export_types,
        profiler_level=level_map[args.prof_level],
        aic_metrics=metrics_map[args.prof_aic_metrics],
        mstx=use_mstx,
        l2_cache=(args.prof_aic_metrics == "L2Cache"),
        op_attr=False,
        data_simplification=True,
        record_op_args=False,
        gc_detect_threshold=None,
    )

    safe_host = re.sub(r"[^A-Za-z0-9_-]", "_", socket.gethostname())
    worker_name = f"rank{rank:02d}_{safe_host}"

    sync()
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        schedule=p.schedule(
            wait=args.prof_wait,
            warmup=args.prof_warmup,
            active=args.prof_active,
            repeat=args.prof_repeat,
            skip_first=0,
        ),
        on_trace_ready=p.tensorboard_trace_handler(
            str(prof_dir),
            worker_name=worker_name,
            analyse_flag=bool(args.prof_analyse),
        ),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        with_flops=False,
        experimental_config=experimental_config,
    ) as prof:
        for step_idx in range(total_steps):
            _run_one_step(step_idx)
            prof.step()
    sync()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=8)
    ap.add_argument("--urma", type=int, default=1)
    ap.add_argument("--trace", type=int, default=1)
    ap.add_argument("--ascendc", type=int, default=1)
    ap.add_argument("--cores", type=int, default=32)
    # Ascend PyTorch Profiler options (ref: atlasprofiling_16_0033.html)
    ap.add_argument("--torch-prof-dir", type=str, default="")
    ap.add_argument("--prof-level", type=str, default="Level1", choices=["Level_none", "Level0", "Level1", "Level2"])
    ap.add_argument("--prof-aic-metrics", type=str, default="PipeUtilization",
                    choices=["AiCoreNone", "PipeUtilization", "ArithmeticUtilization",
                             "Memory", "MemoryL0", "MemoryUB", "ResourceConflictRatio", "L2Cache"])
    ap.add_argument("--prof-export-type", type=str, default="both", choices=["text", "db", "both"])
    ap.add_argument("--prof-wait", type=int, default=1)
    ap.add_argument("--prof-warmup", type=int, default=2)
    ap.add_argument("--prof-active", type=int, default=3)
    ap.add_argument("--prof-repeat", type=int, default=1)
    ap.add_argument("--prof-analyse", type=int, default=0)
    ap.add_argument("--prof-ranks", type=str, default="all")
    ap.add_argument("--prof-mstx", type=int, default=1)
    ap.add_argument("--prof-barrier", type=int, default=1)
    args = ap.parse_args()

    ep = args.ep
    num_experts = LOCAL_EXPERTS * ep
    use_urma = bool(args.urma)
    hosts = [r // 8 for r in range(ep)]

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    torch.npu.matmul.allow_hf32 = False
    dist.init_process_group(backend="hccl", timeout=timedelta(minutes=10))
    group = dist.group.WORLD
    cpu = dist.new_group(backend="gloo", timeout=timedelta(minutes=10))
    rank = dist.get_rank()
    assert dist.get_world_size() == ep

    tmp_dir = Path(os.environ.get("TMPDIR", "/tmp/tl_moe_test"))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    s4.TL_URMA_SO_PATH = tmp_dir / "libtl_urma_channels.so"

    def build(trace_flag):
        return s4.build_mega_moe_stage4(
            ep, num_experts, SH, T, K, H, I, has_rms_norm=True, low_latency=True,
            soft_clamp=False, combine_urma=use_urma, use_sentinel_combine=True,
            trace=trace_flag, num_ai_cores=args.cores)

    if local_rank == 0:
        if use_urma:
            s4.ensure_urma_lib()
        ker, layout = build(False)
        ker_tr, _ = build(True) if args.trace else (None, None)
    dist.barrier(group=cpu)
    if local_rank != 0:
        ker, layout = build(False)
        ker_tr, _ = build(True) if args.trace else (None, None)
    sync()

    routed = (baseline.make_npu_fp4((LOCAL_EXPERTS, 2 * I, H), 20000 + rank),
              baseline.make_npu_fp4((LOCAL_EXPERTS, H, I), 21000 + rank))
    shared = (baseline.make_npu_fp8((2 * I, H), 24000), baseline.make_npu_fp8((H, I), 25000))
    rms = torch.randn((H,), dtype=torch.bfloat16, device="npu",
                      generator=torch.Generator(device="npu").manual_seed(26000))
    x, sf = baseline.make_npu_fp8((T, H), 22000 + rank)
    idx, routing = baseline.make_topk(T, K, num_experts, rank, "uniform")
    inputs = (x, sf, idx, routing)
    local_hist = torch.bincount(idx.cpu().flatten(), minlength=num_experts)
    dist.all_reduce(local_hist, group=cpu)
    expected = local_hist[rank * LOCAL_EXPERTS:(rank + 1) * LOCAL_EXPERTS].to(torch.int32)

    routed_tl = s4.transform_weights_stage4(*routed)
    shared_tl = s4.transform_weights_stage4(*shared)
    weights_tl = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous()
                       for pair in routed_tl for t in pair) + tuple(t for pair in shared_tl for t in pair)

    sync()
    sb = dg.SymmBuffer(group, num_experts, T, K, H, I, num_shared_experts=SH)
    ws_full = sb.buffer.view(torch.uint8)
    assert ws_full.nbytes >= layout.num_aligned_bytes
    ws = ws_full[:layout.num_aligned_bytes]
    ptrs = sb.handle.buffer_ptrs
    offsets = (torch.tensor(ptrs, dtype=torch.int64) - ptrs[rank]).to("npu")
    views = layout.slice_views(ws)
    work = tuple(views[key] for key in WORK_KEYS)

    mgr = None
    if use_urma:
        comm = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        mgr = s4.UrmaChannelManager(comm, ws, rank, ep, hosts, buffer_name=f"tl_fast_ep{ep}")
    sync()

    def reset_ws():
        sync()
        layout.init_workspace(ws, use_sentinel=True)
        for key, tensor in zip(("in_x", "in_x_sf", "topk_idx", "topk_weights"), inputs):
            views[key].copy_(tensor.view(torch.uint16) if key == "in_x_sf" else tensor)
        sync()

    def launch_tl(kernel, y, stats):
        extra = (mgr.device_channels_addr, mgr.urma_rows) if use_urma else ()
        kernel(ws, offsets, *work, *weights_tl, rms, y, stats, T, rank, CLAMP, EPS, *extra)

    reset_ws()
    ys = [torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu") for _ in range(3)]
    stats = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device="npu")
    for i in range(3):
        launch_tl(ker, ys[i], stats)
        sync()
    neq12 = bit_neq(ys[0], ys[1])
    neq13 = bit_neq(ys[0], ys[2])
    nans = sum(int(torch.isnan(y).sum()) for y in ys)
    infs = sum(int(torch.isinf(y).sum()) for y in ys)
    st_ok = int(torch.equal(stats.cpu(), 3 * expected))
    acc_t = torch.tensor([neq12, neq13, nans, infs, st_ok], dtype=torch.int64)
    dist.all_reduce(acc_t, group=cpu)
    emit("tl_acc", {"ep": ep, "E": num_experts, "urma": use_urma,
                    "det_neq_12": int(acc_t[0]), "det_neq_13": int(acc_t[1]),
                    "nan": int(acc_t[2]), "inf": int(acc_t[3]), "stats_ok": int(acc_t[4])})
    ref = fp32_reference(rank, ep, inputs, routed, shared, rms)
    if rank == 0:
        emit("tl_fp32", numeric(ys[0][:16], ref))

    bench_out = torch.empty((T, H), dtype=torch.bfloat16, device="npu")
    sync()
    prof = bench_msprof(lambda: launch_tl(ker, bench_out, stats),
                        num_warmups=2, num_tests=6, barrier_comm_profiling=True,
                        backend="fast", kernel_names=["kernel"])[0]
    local_p = {"rank": rank, "routed_rows": int(expected.sum()),
               "dur_us": prof.dur_us if prof else -1.0}
    if prof:
        for k in PMU_KEYS:
            local_p[k] = getattr(prof, k, None)
        for k in vars(prof):
            if "stall" in k or "ratio" in k:
                local_p[k] = getattr(prof, k, None)
    peers = [None] * ep
    dist.all_gather_object(peers, local_p, group=cpu)
    durs = [p["dur_us"] for p in peers]
    slowest_peer = max(peers, key=lambda p: p["dur_us"])
    slowest_rank = int(slowest_peer["rank"])
    emit("tl_prof", {"min_us": min(durs), "mean_us": sum(durs) / ep, "max_us": max(durs),
                     "spread_us": max(durs) - min(durs), "rank0": peers[0],
                     "slowest": slowest_peer})

    if args.trace and ker_tr is not None:
        sync()
        for _ in range(2):
            launch_tl(ker_tr, bench_out, stats)
            sync()
        local_trace = None
        if rank in (0, slowest_rank):
            off = layout.off_src_token_metadata + 1024 * 8
            tr_bytes = ws[off:off + args.cores * 24 * 8].clone()
            tr_u64 = tr_bytes.view(torch.int64).view(args.cores, 24)
            local_trace = summarize_trace(tr_u64, peers[rank]["dur_us"])
            local_trace["rank"] = rank
            local_trace["routed_rows"] = int(expected.sum())
        if ep == 1:
            emit("tl_trace_rank0", local_trace)
        else:
            gathered_tr = [None] * ep
            dist.all_gather_object(gathered_tr, local_trace, group=cpu)
            if rank == 0:
                emit("tl_trace_rank0", gathered_tr[0])
                if slowest_rank != 0 and gathered_tr[slowest_rank] is not None:
                    emit("tl_trace_slowest", gathered_tr[slowest_rank])
        sync()

    ac_out = None
    launch_ac_fn = None
    if args.ascendc:
        # Also profile AscendC deep_gemm on the exact same shape for reference
        sync()
        ac_out = torch.empty((T, H), dtype=torch.bfloat16, device="npu")
        w1_ac, w1sf_ac = routed[0]
        w2_ac, w2sf_ac = routed[1]
        sw1_ac, sw1sf_ac = shared[0]
        sw2_ac, sw2sf_ac = shared[1]
        try:
            def launch_ac():
                dg.mega_moe(
                    x, sf, idx, routing,
                    w1_ac, w1sf_ac, w2_ac, w2sf_ac,
                    sb,
                    shared_w1=sw1_ac, shared_w1_sf=sw1sf_ac,
                    shared_w2=sw2_ac, shared_w2_sf=sw2sf_ac,
                    rms_weight=rms, rms_eps=EPS,
                    output=ac_out,
                    low_latency=True,
                    activation_clamp=CLAMP,
                    combine_urma=use_urma,
                )
            sync()
            prof_ac_list = bench_msprof(launch_ac, num_warmups=2, num_tests=6,
                                        barrier_comm_profiling=True, backend="fast",
                                        return_all_kernels=True)
            prof_ac = max(prof_ac_list, key=lambda p: getattr(p, "dur_us", 0.0)) if prof_ac_list else None
            lp = {"rank": rank, "dur_us": prof_ac.dur_us if prof_ac else -1.0}
            if prof_ac:
                for k in PMU_KEYS:
                    lp[k] = getattr(prof_ac, k, None)
            peers_ac = [None] * ep
            dist.all_gather_object(peers_ac, lp, group=cpu)
            durs_ac = [p["dur_us"] for p in peers_ac]
            emit("ac_prof", {"min_us": min(durs_ac), "mean_us": sum(durs_ac) / ep,
                             "max_us": max(durs_ac), "rank0": peers_ac[0]})
            launch_ac_fn = launch_ac
        except Exception as exc:
            emit("ac_prof_skip", {"err": str(exc)})

    if args.torch_prof_dir:
        run_torch_npu_profiler(
            args, rank, ep,
            lambda: launch_tl(ker, bench_out, stats),
            launch_ac_fn,
            bench_out, ac_out, stats,
        )
        emit("torch_prof", {
            "dir": args.torch_prof_dir,
            "level": args.prof_level,
            "aic_metrics": args.prof_aic_metrics,
            "export_type": args.prof_export_type,
            "ranks": args.prof_ranks,
            "analyse_inline": bool(args.prof_analyse),
            "steps": {
                "wait": args.prof_wait,
                "warmup": args.prof_warmup,
                "active": args.prof_active,
                "repeat": args.prof_repeat,
            },
        })

    sync()
    if mgr is not None:
        mgr.destroy()
    del work, views, ws
    sb.destroy()
    dist.barrier(group=cpu)
    emit("done", {})
    dist.destroy_process_group()


if __name__ == "__main__":
    with torch.no_grad():
        main()
