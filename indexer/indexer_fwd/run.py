"""Check P1–P8 against native V2 and measure the delivered fwd APIs."""

import argparse
import csv
import hashlib
import json
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from statistics import fmean

from .. import bench


def profile_tasks(torch, profiler, workloads, directory, repeats):
    config = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=config,
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
    ):
        for _, _, launch, _ in workloads:
            for _ in range(repeats):
                launch()
            torch.npu.synchronize()

    files = list(directory.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one kernel_details.csv under {directory}, found {len(files)}")
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        tasks = [
            row for row in csv.DictReader(stream)
            if row["Block Num"].strip().isdigit() and int(row["Block Num"]) > 0
        ]
    tasks.sort(key=lambda row: Decimal(row["Start Time(us)"].strip()))
    if len(tasks) != repeats * sum(kernels for _, _, _, kernels in workloads):
        observed = [(row["Name"], row["Accelerator Core"]) for row in tasks]
        raise RuntimeError(f"Unexpected task count under {directory}: {observed}")

    offset = 0
    for record, provider, _, kernels in workloads:
        end = offset + repeats * kernels
        entries = [
            {"name": task["Name"], "duration_us": float(task["Duration(us)"])}
            for task in tasks[offset:end]
        ]
        samples = [
            sum(task["duration_us"] for task in entries[i:i + kernels])
            for i in range(0, len(entries), kernels)
        ]
        record.setdefault("task", {})[provider] = {
            "mean_us": fmean(samples), "samples_us": samples, "tasks": entries,
        }
        offset = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=bench.CASE_NAMES, default=bench.CASE_NAMES)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cube-cores", type=int, help="Override the visible physical Cube core count")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--inner", type=int, default=8)
    parser.add_argument("--profile-repeat", type=int, default=5, help="msprof task samples, or 0 to skip")
    parser.add_argument("--peak-tflops", type=float, default=973, help="FP8 Cube peak of the test device")
    args = parser.parse_args()
    if min(args.device, args.warmup, args.profile_repeat) < 0 or min(args.repeat, args.inner, args.peak_tflops) <= 0:
        parser.error("Invalid device, repeat count, or peak throughput")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    import torch
    import torch_npu
    from .. import cases, native_acl
    from . import _bind_decode, _bind_prefill, decode_fwd, prefill_fwd

    torch.npu.set_device(args.device)
    provenance = bench.provenance()
    provenance.update(torch=torch.__version__, torch_npu=torch_npu.__version__)
    provenance["delivery_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }
    report = {
        "schema": "private-ascend-indexer-fwd-benchmark/1",
        "device": torch.npu.get_device_name(args.device),
        "cube_cores": args.cube_cores or torch.npu.get_device_properties(args.device).multi_processor_count // 2,
        "provenance": provenance,
        "settings": {key: value for key, value in vars(args).items() if key != "output_dir"},
        "cases": [],
    }
    result_path = args.output_dir / "results.json"
    workloads = []

    with ExitStack() as cleanup:
        for name in args.cases:
            case = int(name[1:])
            batch, rows, keys, ratio = cases.CASES[case - 1]
            top = min(keys, 512)
            phase = "decode" if rows == 1 else "prefill"
            cpu = cases.make_inputs(case)
            device = tuple(t.npu() for t in cpu)
            if phase == "decode":
                delivered = decode_fwd(*device, ratio=ratio)
                forward = _bind_decode(*device, ratio=ratio)
            else:
                delivered = prefill_fwd(*device, ratio=ratio, cube_cores=args.cube_cores)
                forward = _bind_prefill(*device, ratio=ratio, cube_cores=args.cube_cores)

            native = native_acl.Baseline(*device, rows, keys, top, ratio=ratio, batch=batch)
            cleanup.callback(native.close)
            actual = delivered.cpu().squeeze(2)
            reference = native().cpu().squeeze(2)
            cpu_bad_rows = cases.check_reference(*cpu, (actual, reference), ratio)
            raw_differences = int((actual != reference).sum())
            if any(cpu_bad_rows) or raw_differences:
                raise RuntimeError(f"{name}: CPU bad rows {cpu_bad_rows}, AscendC differing slots {raw_differences}")

            timing = bench.measure(torch, {"tilelang": forward, "ascendc": native}, args)
            lengths = ((keys * ratio - rows + q + 1) // ratio for q in range(rows))
            flops = 2 * 32 * 128 * batch * sum(length for length in lengths if length >= top)
            record = {
                "case": name, "phase": phase, "shape": [batch, rows, keys, ratio], "top": top,
                "cpu_bad_rows": cpu_bad_rows, "ascendc_differing_slots": raw_differences,
                "useful_qk_flops": flops, "event": timing,
                "event_speedup": timing["ascendc"]["mean_us"] / timing["tilelang"]["mean_us"],
            }
            report["cases"].append(record)
            workloads.extend(((record, "tilelang", forward, len(forward.kernels)), (record, "ascendc", native, 1)))
            result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{name} {phase}: exact, event speedup {record['event_speedup']:.3f}x", flush=True)

        if args.profile_repeat:
            profile_tasks(torch, torch_npu.profiler, workloads, args.output_dir / "profile", args.profile_repeat)
            for record in report["cases"]:
                tasks = record["task"]
                record["task_speedup"] = tasks["ascendc"]["mean_us"] / tasks["tilelang"]["mean_us"]
                record["task_mfu_pct"] = {
                    provider: record["useful_qk_flops"] / (measurement["mean_us"] * args.peak_tflops * 1e6) * 100
                    for provider, measurement in tasks.items()
                }
            result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
