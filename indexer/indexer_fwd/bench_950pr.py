"""Full 950PR (28 AIC) / 950DT (36 AIC) test & benchmark suite for indexer_fwd.

Tests all delivered operators independently against both exact CPU reference
and same-device AscendC (aclnnQuantLightningIndexerV2):
  - decode            (QM1 strict FP32)
  - prefill           (QM1 strict FP32)
  - prefill_fast_fp16 (QM1 fast FP16)
  - prefill_scale_fp8 (QM3 MXFP8 E8M0)

Outputs under --output-dir (default: indexer/performances/<timestamp>):
  - summary.md   : Markdown table with accuracy, task_duration(us), AscendC speedup, MFU/BWU
  - summary.csv  : CSV table with the exact same columns
  - results.json : Full provenance, accuracy diagnostics, and raw Level0 task samples
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes as C
from decimal import Decimal
import json
from pathlib import Path
import shutil
from statistics import fmean
import subprocess
import sys
import time

ACL_FLOAT8_E8M0 = 37

# Test suites derived from indexer_fwd/README.md and TEST_SPEC.md (dense BSND range)
OPERATOR_CASES = {
    "prefill": [
        ("P1", (1, 512, 256, 2), 442),
        ("P2", (1, 4096, 2048, 2), 443),
        ("P3", (4, 2048, 2048, 1), 444),
        ("PF_512_R1", (1, 512, 512, 1), 601),
        ("PF_B4_512_R1", (4, 512, 512, 1), 602),
        ("PF_B2_1024_R1", (2, 1024, 1024, 1), 603),
        ("PF_B2_2048_R2", (2, 4096, 2048, 2), 604),
    ],
    "prefill_fast_fp16": [
        ("P2_F16", (1, 4096, 2048, 2), 443),
        ("P3_F16", (4, 2048, 2048, 1), 444),
        ("PF_B2_2048_R2_F16", (2, 4096, 2048, 2), 604),
    ],
    "prefill_scale_fp8": [
        ("MX_P1", (1, 512, 256, 2), 742),
        ("MX_P2", (1, 4096, 2048, 2), 743),
        ("MX_P3", (4, 2048, 2048, 1), 744),
        ("MX_512_R1", (1, 512, 512, 1), 751),
        ("MX_B2_1024_R1", (2, 1024, 1024, 1), 752),
        ("MX_B2_2048_R2", (2, 4096, 2048, 2), 753),
    ],
    "decode": [
        ("P4", (1, 1, 2048, 1), 445),
        ("P5", (16, 1, 2048, 2), 446),
        ("P6", (1, 1, 32768, 2), 447),
        ("P7", (1, 1, 32768, 1), 448),
        ("P8", (1, 1, 32768, 1), 449),
        ("D_512_B1", (1, 1, 512, 1), 611),
        ("D_512_B8", (8, 1, 512, 1), 612),
        ("D_512_B128", (128, 1, 512, 1), 613),
        ("D_8192_B1", (1, 1, 8192, 1), 614),
        ("D1", (32, 1, 32768, 1), 615),
        ("D2", (64, 1, 32768, 1), 616),
    ],
}


def _compile_worker(spec):
    import tilelang
    from indexer.indexer_fwd.decode import decode_fused_kernel
    from indexer.indexer_fwd.prefill import prefill_kernel
    from indexer.indexer_fwd.prefill_fast_fp16 import prefill_fast_fp16_kernel
    from indexer.indexer_fwd.prefill_scale_fp8 import prefill_scale_fp8_kernel

    op_name, case_name, shape, cores = spec
    batch, rows, keys, ratio = shape
    top = min(keys, 512)
    if op_name == "decode":
        small_tile = keys < 2048 or batch * keys <= 4096
        tile = 256 if small_tile else 512
        stages = 2 if small_tile else 3
        fn = decode_fused_kernel(
            batch, keys, top, launch_blocks=cores, tile=tile, pipe_stages=stages,
        )
    else:
        builders = {
            "prefill": prefill_kernel,
            "prefill_fast_fp16": prefill_fast_fp16_kernel,
            "prefill_scale_fp8": prefill_scale_fp8_kernel,
        }
        blocks = min(cores, batch * (rows // 8))
        fn = builders[op_name](batch, rows, keys, ratio, top, blocks)
    tilelang.compile(fn, target="ascend")
    return f"{op_name}/{case_name}"


def precompile_all(operators, cores, workers):
    seen = set()
    specs = []
    for op_name in operators:
        for case_name, shape, _ in OPERATOR_CASES[op_name]:
            key = (op_name, shape, cores)
            if key not in seen:
                seen.add(key)
                specs.append((op_name, case_name, shape, cores))
    print(f"Pre-compiling {len(specs)} unique kernels ({cores} AIC, {workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done in pool.map(_compile_worker, specs):
            print(f"  compiled {done}", flush=True)


def make_qm1_inputs(shape, seed):
    import torch
    batch, rows, keys, _ = shape
    torch.manual_seed(seed)
    return (
        torch.randn(batch, rows, 32, 128).to(torch.float8_e4m3fn),
        torch.randn(batch, keys, 1, 128).to(torch.float8_e4m3fn),
        torch.rand(batch, rows, 32) + 0.5,
        torch.rand(batch, keys, 1) + 0.5,
        torch.randn(batch, rows, 32) / 64,
    )


def make_qm3_inputs(shape, seed):
    import torch
    batch, rows, keys, _ = shape
    torch.manual_seed(seed)
    return (
        torch.randn(batch, rows, 32, 128).to(torch.float8_e4m3fn),
        torch.randn(batch, keys, 1, 128).to(torch.float8_e4m3fn),
        torch.randint(125, 130, (batch, rows, 32, 2, 2), dtype=torch.uint8),
        torch.randint(125, 130, (batch, keys, 1, 2, 2), dtype=torch.uint8),
        torch.randn(batch, rows, 32) / 64,
    )


def check_accuracy_qm1(query, key, qs, ks, w, actual, ratio, *, recall_mode=False):
    import torch
    batch, rows = query.shape[:2]
    keys = key.shape[1]
    top = actual.shape[-1]
    bad_rows = 0
    hits = 0
    total_valid = 0
    positions = torch.arange(keys)[None, :]
    for n in range(batch):
        key_t = key[n, :, 0].float().T
        for s in range(0, rows, 32):
            e = min(s + 32, rows)
            heads = (query[n, s:e].float() @ key_t).relu()
            scores = (heads * (qs[n, s:e] * w[n, s:e])[:, :, None]).sum(1) * ks[n, :, 0]
            lengths = (keys * ratio - rows + torch.arange(s, e) + 1) // ratio
            ranked = scores.bfloat16().masked_fill(positions >= lengths[:, None], -torch.inf)
            tk = ranked.topk(top)
            cutoff = tk.values[:, -1, None]
            idx = actual[n, s:e]
            if recall_mode:
                for i in range(e - s):
                    vis = int(min(lengths[i], top))
                    hits += len(set(tk.indices[i, :vis].tolist()) & set(idx[i, :vis].tolist()))
                    total_valid += vis
            else:
                valid = idx >= 0
                count = valid.sum(1)
                safe = idx.clamp(0, keys - 1)
                mask = torch.zeros(e - s, keys + 1, dtype=torch.bool)
                mask.scatter_(1, torch.where(valid, safe, keys), True)
                selected = mask[:, :keys]
                bad = (
                    (idx < -1).any(1)
                    | (idx >= lengths[:, None]).any(1)
                    | (count != lengths.clamp_max(top))
                    | (selected.sum(1) != count)
                    | (valid & (ranked.gather(1, safe) < cutoff)).any(1)
                    | ((ranked > cutoff) & ~selected).any(1)
                )
                bad_rows += int(bad.sum())
    if recall_mode:
        recall = hits / max(total_valid, 1)
        return recall >= 0.9990, -1, recall
    return bad_rows == 0, bad_rows, (1.0 if bad_rows == 0 else 0.0)


def check_accuracy_qm3(query, key, qs, ks, w, actual, ratio):
    import torch
    batch, rows = query.shape[:2]
    keys = key.shape[1]
    top = actual.shape[-1]
    bad_rows = 0
    positions = torch.arange(keys)[None, :]
    for n in range(batch):
        ks_exp = ks[n, :, 0].reshape(keys, 4).float() - 127.0
        ks_f = torch.pow(2.0, ks_exp).repeat_interleave(32, dim=-1)
        key_t = (key[n, :, 0].float() * ks_f).T
        for s in range(0, rows, 32):
            e = min(s + 32, rows)
            qs_exp = qs[n, s:e].reshape(e - s, 32, 4).float() - 127.0
            qs_f = torch.pow(2.0, qs_exp).repeat_interleave(32, dim=-1)
            heads = ((query[n, s:e].float() * qs_f) @ key_t).relu()
            scores = (heads * w[n, s:e, :, None]).sum(1)
            lengths = (keys * ratio - rows + torch.arange(s, e) + 1) // ratio
            ranked = scores.bfloat16().masked_fill(positions >= lengths[:, None], -torch.inf)
            cutoff = ranked.topk(top).values[:, -1, None]
            idx = actual[n, s:e]
            valid = idx >= 0
            count = valid.sum(1)
            safe = idx.clamp(0, keys - 1)
            mask = torch.zeros(e - s, keys + 1, dtype=torch.bool)
            mask.scatter_(1, torch.where(valid, safe, keys), True)
            selected = mask[:, :keys]
            bad = (
                (idx < -1).any(1)
                | (idx >= lengths[:, None]).any(1)
                | (count != lengths.clamp_max(top))
                | (selected.sum(1) != count)
                | (valid & (ranked.gather(1, safe) < cutoff)).any(1)
                | ((ranked > cutoff) & ~selected).any(1)
            )
            bad_rows += int(bad.sum())
    return bad_rows == 0, bad_rows, (1.0 if bad_rows == 0 else 0.0)


def _desc_with_dtype(tensor, base, acl_dt):
    from indexer import native_acl
    ndim = tensor.dim()
    dims = (native_acl.I * ndim)(*tensor.shape)
    strides = (native_acl.I * ndim)(*tensor.stride())
    ptr = base.aclCreateTensor(dims, ndim, acl_dt, strides, 0, 2, dims, ndim, tensor.data_ptr())
    if not ptr:
        raise RuntimeError(f"aclCreateTensor failed for shape={tensor.shape} dt={acl_dt}")
    return ptr


class BaselineMX:
    """Thin ACLNN V2 quant_mode=3 (MXFP8 E8M0) binding matching native_acl.Baseline."""

    def __init__(self, q, k, qs, ks, w, rows, keys, topk, ratio=1, batch=1):
        import torch
        from indexer import native_acl

        self.ops, self.base = native_acl.load_api()
        self.stream = torch.npu.current_stream().npu_stream
        self.out = torch.empty((batch, rows, 1, topk), device="npu", dtype=torch.int32)
        self.meta = torch.zeros(1024, device="npu", dtype=torch.int32)
        self.val = torch.empty(0, device="npu", dtype=torch.bfloat16)
        self.res = torch.zeros(batch, dtype=torch.int32, device="npu")
        self.tensors = [q, k, w, qs, ks, self.meta, self.out, self.val, self.res]
        self.desc = []
        try:
            self.desc.append(_desc_with_dtype(q, self.base, native_acl.DT[torch.float8_e4m3fn]))
            self.desc.append(_desc_with_dtype(k, self.base, native_acl.DT[torch.float8_e4m3fn]))
            self.desc.append(_desc_with_dtype(w, self.base, native_acl.DT[torch.float32]))
            self.desc.append(_desc_with_dtype(qs, self.base, ACL_FLOAT8_E8M0))
            self.desc.append(_desc_with_dtype(ks, self.base, ACL_FLOAT8_E8M0))
            self.desc.append(_desc_with_dtype(self.meta, self.base, native_acl.DT[torch.int32]))
            self.desc.append(_desc_with_dtype(self.out, self.base, native_acl.DT[torch.int32]))
            self.desc.append(_desc_with_dtype(self.val, self.base, native_acl.DT[torch.bfloat16]))
            self.desc.append(_desc_with_dtype(self.res, self.base, native_acl.DT[torch.int32]))
            q_d, k_d, w_d, qs_d, ks_d, m_d, o_d, v_d, r_d = self.desc
            self.scratch = {}
            r_arg = r_d if ratio != 1 else None
            self.launch(
                "Metadata",
                [
                    None, None, None, None, r_arg, 32, 1, 128, topk, 3,
                    batch, rows, keys, b"BSND", b"BSND", 3, ratio, m_d,
                ],
                [native_acl.P] * 5 + [native_acl.I] * 8
                + [native_acl.S, native_acl.S, native_acl.I, native_acl.I, native_acl.P],
            )
            torch.npu.synchronize()
        except Exception:
            self.close()
            raise
        self.args = [
            q_d, k_d, w_d, qs_d, ks_d, None, None, None, None, r_arg, None, None,
            m_d, topk, 3, -1, b"BSND", b"BSND", 3, ratio, 0, o_d, v_d,
        ]
        self.types = (
            [native_acl.P] * 13 + [native_acl.I] * 3
            + [native_acl.S, native_acl.S] + [native_acl.I] * 3 + [native_acl.P, native_acl.P]
        )

    def launch(self, suffix, args, types):
        import torch
        from indexer import native_acl

        name = "aclnnQuantLightningIndexerV2" + suffix
        get = getattr(self.ops, name + "GetWorkspaceSize")
        get.argtypes = types + [native_acl.PU, native_acl.PP]
        run = getattr(self.ops, name)
        run.argtypes = [native_acl.P, native_acl.U, native_acl.P, native_acl.P]
        size = native_acl.U()
        exe = native_acl.P()
        rc = get(*args, C.byref(size), C.byref(exe))
        if rc:
            raise RuntimeError(f"{name} workspace status {rc}")
        if size.value and (suffix not in self.scratch or self.scratch[suffix].numel() < size.value):
            self.scratch[suffix] = torch.empty(size.value, dtype=torch.uint8, device="npu")
        buf = self.scratch[suffix].data_ptr() if size.value else None
        rc = run(buf, size, exe, self.stream)
        if rc:
            raise RuntimeError(f"{name} launch status {rc}")

    def __call__(self):
        self.launch("", self.args, self.types)
        return self.out

    def close(self):
        import torch
        try:
            torch.npu.synchronize()
        finally:
            for ptr in self.desc:
                self.base.aclDestroyTensor(ptr)
            self.desc.clear()


def useful_flops(batch, rows, keys, ratio):
    top = min(keys, 512)
    lengths = ((keys * ratio - rows + q + 1) // ratio for q in range(rows))
    return 2 * 32 * 128 * batch * sum(length for length in lengths if length >= top)


def decode_bytes(batch, keys, top=512):
    return batch * (32 * 128 + keys * 128 + 32 * 4 + keys * 4 + 32 * 4 + top * 4)


def profile_workloads(torch, profiler, workloads, prof_dir, repeats):
    """Profile all (record, provider, callable) items in one Level0 sweep.

    Inserts a 5 ms host gap between distinct workloads so multi-kernel AscendC
    providers (e.g. LI + LD on long decode) cluster cleanly without task-count errors.
    """
    total_reps = repeats + 1
    cfg = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=cfg,
        on_trace_ready=profiler.tensorboard_trace_handler(str(prof_dir)),
    ):
        for _, _, fn in workloads:
            for _ in range(total_reps):
                fn()
            torch.npu.synchronize()
            time.sleep(0.006)

    csv_files = list(prof_dir.rglob("kernel_details.csv"))
    if len(csv_files) != 1:
        raise RuntimeError(f"Expected 1 kernel_details.csv under {prof_dir}, got {len(csv_files)}")
    with csv_files[0].open(encoding="utf-8-sig", newline="") as stream:
        tasks = [
            row for row in csv.DictReader(stream)
            if row["Block Num"].strip().isdigit() and int(row["Block Num"]) > 0
        ]
    tasks.sort(key=lambda r: Decimal(r["Start Time(us)"].strip()))

    # Split tasks into workload clusters using the 6 ms inter-workload sleep gap (> 2500 us)
    clusters = []
    cur = []
    prev_end = None
    for row in tasks:
        start = Decimal(row["Start Time(us)"].strip())
        dur = Decimal(row["Duration(us)"].strip())
        if prev_end is not None and (start - prev_end) > Decimal("2500"):
            clusters.append(cur)
            cur = []
        cur.append(float(dur))
        prev_end = start + dur
    if cur:
        clusters.append(cur)

    if len(clusters) != len(workloads):
        raise RuntimeError(
            f"Profiler cluster count {len(clusters)} != workload count {len(workloads)}"
        )

    for (record, provider, _), durs in zip(workloads, clusters):
        if len(durs) % total_reps != 0:
            raise RuntimeError(
                f"{record['operator']}/{record['case']} {provider}: "
                f"{len(durs)} tasks not divisible by {total_reps}"
            )
        k_per_call = len(durs) // total_reps
        call_durs = [
            sum(durs[i * k_per_call : (i + 1) * k_per_call])
            for i in range(total_reps)
        ]
        steady_us = fmean(call_durs[1:])
        record.setdefault("task", {})[provider] = {
            "mean_us": round(steady_us, 2),
            "cold_us": round(call_durs[0], 2),
            "samples_us": [round(x, 2) for x in call_durs],
            "kernels_per_call": k_per_call,
        }


def write_summaries(records, output_dir, latest_dir, meta):
    headers = [
        "operator",
        "case",
        "shape(B,S,C,r)",
        "accuracy(pass/fail)",
        "task_duration(us)",
        "ascendc_duration(us)",
        "ascendc_speedup",
        "perf_pct(MFU/BWU)",
    ]
    rows_data = []
    for rec in records:
        acc_str = rec["accuracy_label"]
        tl_us = f"{rec['task_duration_us']:.2f}"
        ac_us = f"{rec['ascendc_duration_us']:.2f}" if rec["ascendc_duration_us"] is not None else "N/A"
        spd = f"{rec['ascendc_speedup']:.2f}x" if rec["ascendc_speedup"] is not None else "N/A"
        perf = rec["perf_pct_label"]
        rows_data.append([
            rec["operator"],
            rec["case"],
            str(tuple(rec["shape"])),
            acc_str,
            tl_us,
            ac_us,
            spd,
            perf,
        ])

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows_data)

    md_lines = [
        "# Lightning Indexer 950PR Full Benchmark Summary",
        "",
        f"- **Device**: `{meta['device']}` ({meta['cube_cores']} AIC / {meta['cube_cores'] * 2} AIV)",
        f"- **Roofline Peaks**: FP8 Cube = `{meta['peak_tflops']:.0f} TFLOP/s`, HBM = `{meta['hbm_gbps']:.0f} GB/s`",
        f"- **Git Commit**: `{meta['git_commit']}`",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        "",
        "| " + " | ".join(headers) + " |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows_data:
        md_lines.append("| " + " | ".join(row) + " |")
    md_text = "\n".join(md_lines) + "\n"
    md_path = output_dir / "summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    if latest_dir is not None:
        shutil.copy2(csv_path, latest_dir / "latest_summary.csv")
        shutil.copy2(md_path, latest_dir / "latest_summary.md")

    print("\n" + md_text, flush=True)


def run_benchmark(args):
    import torch
    import torch_npu
    from indexer import native_acl
    from indexer.indexer_fwd import (
        _bind_decode,
        _bind_prefill,
        _bind_prefill_fast_fp16,
        _bind_prefill_scale_fp8,
    )

    torch.npu.set_device(args.device)
    dev_name = torch.npu.get_device_name(args.device)
    detected_cores = torch.npu.get_device_properties(args.device).multi_processor_count // 2
    cores = args.cube_cores or detected_cores
    peak_tflops = args.peak_tflops or (756.0 if cores <= 28 else 973.0)
    hbm_gbps = args.hbm_gbps or (1600.0 if cores <= 28 else 4000.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_commit = "unknown"

    meta = {
        "device": dev_name,
        "cube_cores": cores,
        "peak_tflops": peak_tflops,
        "hbm_gbps": hbm_gbps,
        "git_commit": git_commit,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "operators": args.operators,
        "repeats": args.repeats,
    }
    print(
        f"Running on {dev_name}: {cores} AIC, peak={peak_tflops:.0f} TFLOP/s, "
        f"HBM={hbm_gbps:.0f} GB/s",
        flush=True,
    )

    records = []
    workloads = []
    baselines_to_close = []

    try:
        for op_name in args.operators:
            is_mx = op_name == "prefill_scale_fp8"
            is_f16 = op_name == "prefill_fast_fp16"
            is_decode = op_name == "decode"
            for case_name, shape, seed in OPERATOR_CASES[op_name]:
                batch, rows, keys, ratio = shape
                top = min(keys, 512)
                cpu_inputs = make_qm3_inputs(shape, seed) if is_mx else make_qm1_inputs(shape, seed)
                dev_inputs = tuple(t.npu() for t in cpu_inputs)

                if is_decode:
                    fwd = _bind_decode(*dev_inputs, ratio=ratio, cube_cores=cores)
                elif is_mx:
                    fwd = _bind_prefill_scale_fp8(*dev_inputs, ratio=ratio, cube_cores=cores)
                elif is_f16:
                    fwd = _bind_prefill_fast_fp16(*dev_inputs, ratio=ratio, cube_cores=cores)
                else:
                    fwd = _bind_prefill(*dev_inputs, ratio=ratio, cube_cores=cores)

                actual = fwd().cpu().squeeze(2)
                if is_mx:
                    ok, bad_rows, recall = check_accuracy_qm3(*cpu_inputs, actual, ratio)
                    acc_label = f"{'PASS' if ok else 'FAIL'} (bad={bad_rows})"
                elif is_f16:
                    ok, bad_rows, recall = check_accuracy_qm1(
                        *cpu_inputs, actual, ratio, recall_mode=True,
                    )
                    acc_label = f"{'PASS' if ok else 'FAIL'} (R={recall * 100:.2f}%)"
                else:
                    ok, bad_rows, recall = check_accuracy_qm1(
                        *cpu_inputs, actual, ratio, recall_mode=False,
                    )
                    acc_label = f"{'PASS' if ok else 'FAIL'} (bad={bad_rows})"

                rec = {
                    "operator": op_name,
                    "case": case_name,
                    "shape": list(shape),
                    "top": top,
                    "accuracy_pass": ok,
                    "bad_cpu_rows": bad_rows,
                    "recall": round(recall, 6),
                    "accuracy_label": acc_label,
                    "ascendc_error": None,
                }
                records.append(rec)
                workloads.append((rec, "tilelang", fwd))

                if not args.skip_ascendc:
                    try:
                        if is_mx:
                            native = BaselineMX(
                                *dev_inputs, rows, keys, top, ratio=ratio, batch=batch,
                            )
                        else:
                            native = native_acl.Baseline(
                                *dev_inputs, rows, keys, top, ratio=ratio, batch=batch,
                            )
                        native()
                        torch.npu.synchronize()
                        baselines_to_close.append(native)
                        workloads.append((rec, "ascendc", native))
                    except Exception as exc:
                        rec["ascendc_error"] = str(exc)

                print(
                    f"[CHK] {op_name:18s} {case_name:18s} {str(shape):20s} {acc_label}",
                    flush=True,
                )

        profile_workloads(
            torch, torch_npu.profiler, workloads, args.output_dir / "profile", args.repeats,
        )
    finally:
        for native in baselines_to_close:
            native.close()

    for rec in records:
        batch, rows, keys, ratio = rec["shape"]
        tl_us = rec["task"]["tilelang"]["mean_us"]
        ac_info = rec["task"].get("ascendc")
        ac_us = ac_info["mean_us"] if ac_info else None
        rec["task_duration_us"] = tl_us
        rec["ascendc_duration_us"] = ac_us
        rec["ascendc_speedup"] = round(ac_us / tl_us, 3) if ac_us else None

        if rec["operator"] == "decode":
            total_bytes = decode_bytes(batch, keys, rec["top"])
            bw_gbs = total_bytes / (tl_us * 1e-6) / 1e9
            bwu_pct = bw_gbs / hbm_gbps * 100.0
            rec["metric_kind"] = "BWU"
            rec["bw_gbs"] = round(bw_gbs, 2)
            rec["perf_pct"] = round(bwu_pct, 2)
            rec["perf_pct_label"] = f"BWU {bwu_pct:.2f}% ({bw_gbs:.0f} GB/s)"
        else:
            flops = useful_flops(batch, rows, keys, ratio)
            mfu_pct = flops / (tl_us * peak_tflops * 1e6) * 100.0
            rec["metric_kind"] = "MFU"
            rec["useful_flops"] = flops
            rec["perf_pct"] = round(mfu_pct, 2)
            rec["perf_pct_label"] = f"MFU {mfu_pct:.2f}%"

    report = {"meta": meta, "cases": records}
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    latest_dir = args.output_dir.parent if args.update_latest else None
    write_summaries(records, args.output_dir, latest_dir, meta)

    failed = [f"{r['operator']}/{r['case']}" for r in records if not r["accuracy_pass"]]
    if failed:
        print(f"ERROR: accuracy check failed on: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--operators",
        nargs="+",
        choices=list(OPERATOR_CASES.keys()),
        default=["decode", "prefill", "prefill_fast_fp16", "prefill_scale_fp8"],
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cube-cores", type=int, default=None)
    parser.add_argument("--peak-tflops", type=float, default=None)
    parser.add_argument("--hbm-gbps", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--skip-ascendc", action="store_true")
    parser.add_argument("--update-latest", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "performances" / "latest",
    )
    args = parser.parse_args()

    if args.compile_only:
        cores = args.cube_cores or 28
        precompile_all(args.operators, cores, args.workers)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
