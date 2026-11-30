"""Run the R10 prefill comparison and a P1 HBM measurement on one device."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys


VARIANTS = {
    1: ["r8", "skip-short"],
    2: ["r8", "resident", "skip-short", "resident-skip-short"],
    3: ["r8", "resident", "skip-short", "rotate-batches", "r10-full"],
}
PEAKS = {("950PR", 28): (756, 1600), ("950DT", 36): (973, 4000)}
READ = "read_main_memory_datas(KB)"
WRITE = "write_main_memory_datas(KB)"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key.strip(): value.strip() for key, value in row.items() if key and value is not None}
                for row in csv.DictReader(stream)]


def hbm_summary(directory, peak_gbps, cores):
    # One profiled launch, with per-lane data and its matching task duration.
    files = list(directory.rglob("Memory.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one Memory.csv, found {len(files)}")
    memory_path = files[0]
    op_path = memory_path.with_name("OpBasicInfo.csv")
    basic = csv_rows(op_path)
    if len(basic) != 1 or basic[0]["Op Name"] != "main_kernel" or int(basic[0]["Block Dim"]) != cores:
        raise ValueError("OpBasicInfo.csv does not describe one matching main_kernel launch")
    duration = float(basic[0]["Task Duration(us)"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid profiler Task Duration")
    details = csv_rows(memory_path)
    lanes = [row for row in details if row["block_id"].isdigit()]
    totals = [row for row in details if row["block_id"].lower() in ("all", "total", "summary")]
    if len(lanes) + len(totals) != len(details):
        raise ValueError("Unrecognized rows in Memory.csv")
    if lanes:
        identities = {(int(row["block_id"]), row["sub_block_id"]) for row in lanes}
        if len(identities) != len(lanes) or {block for block, _ in identities} != set(range(cores)):
            raise ValueError("Mismatched or duplicated block rows in Memory.csv")
    elif len(totals) != 1:
        raise ValueError("Memory.csv is missing per-block counters or a single total")
    rows = lanes or totals
    values = [[float(row[field]) for row in rows] for field in (READ, WRITE)]
    if any(not math.isfinite(n) or n < 0 for column in values for n in column):
        raise ValueError("Memory.csv contains invalid main-memory counters")
    read_bytes, write_bytes = (math.fsum(column) * 1024 for column in values)
    bandwidth = (read_bytes + write_bytes) / duration / 1000
    return {
        "status": "measured", "profiler_task_us": duration,
        "read_bytes": read_bytes, "write_bytes": write_bytes,
        "bandwidth_gbps": bandwidth, "peak_gbps": peak_gbps, "bwu_pct": 100 * bandwidth / peak_gbps,
        "counter_unit_bytes": 1024, "row_count": len(rows), "aggregation": "lanes" if lanes else "total",
        "memory_csv": str(memory_path.relative_to(directory.parent)),
        "op_basic_info_csv": str(op_path.relative_to(directory.parent)),
    }


def performance(data, peak_tflops):
    batch, rows, keys, ratio = data["shape"]
    visible = ((keys * ratio - rows + q + 1) // ratio for q in range(rows))
    flops = 2 * 32 * 128 * batch * sum(n for n in visible if n >= data["top"])
    native_task = data["variants"].get("ascendc", {}).get("task", {}).get("ascendc", {}).get("mean_us")
    native_event = fmean(trial["ascendc"]["mean_us"] for trial in data["event_trials"])
    for name, variant in data["variants"].items():
        task = variant.get("task", {}).get(name, {}).get("mean_us")
        event_samples = [trial[name]["mean_us"] for trial in data["event_trials"] if name in trial]
        event = fmean(event_samples) if event_samples else None
        yield {
            "case": data["case"], "variant": name, "status": variant.get("status", "passed"),
            "task_us": task, "task_speedup": native_task / task if native_task and task else None,
            "event_us": event, "event_speedup": native_event / event if event else None,
            "cube_mfu_pct": 100 * flops / (task * peak_tflops * 1e6) if task else None,
            "ascendc_differing_slots": variant.get("ascendc_differing_slots"),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cube-cores", type=int, default=os.getenv("NUM_CORES") or None,
                        help="Mixed blocks. Defaults to the detected physical AIC count")
    parser.add_argument("--peak-tflops", type=float)
    parser.add_argument("--hbm-gbps", type=float)
    parser.add_argument("--cases", nargs="+", choices=("P1", "P2", "P3"), default=["P1", "P2", "P3"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--inner", type=int, default=12)
    parser.add_argument("--profile-repeat", type=int, default=10)
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()
    if min(args.device, args.warmup, args.profile_repeat) < 0 or min(args.repeat, args.inner) < 1:
        parser.error("Invalid device or sample count")

    import torch
    import torch_npu  # Registers the NPU runtime.

    torch.npu.set_device(args.device)
    device = torch.npu.get_device_name(args.device)
    physical = torch.npu.get_device_properties(args.device).multi_processor_count // 2
    cores = physical if args.cube_cores is None else args.cube_cores
    if not 1 <= cores <= physical:
        parser.error(f"--cube-cores must be between 1 and the detected {physical} AICs")
    default_peak, default_bandwidth = PEAKS.get((device.split("_")[0].removeprefix("Ascend"), physical), (None, None))
    peak = default_peak if args.peak_tflops is None else args.peak_tflops
    bandwidth = default_bandwidth if args.hbm_gbps is None else args.hbm_gbps
    if not peak or not bandwidth or not all(math.isfinite(n) and n > 0 for n in (peak, bandwidth)):
        parser.error("Specify --peak-tflops and --hbm-gbps for an unrecognized device")

    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    print(f"{device}: {physical} physical AICs, {cores} mixed blocks, nominal {peak} TFLOP/s and {bandwidth} GB/s")
    common = [sys.executable, "-m", "indexer.experiments.r9_prefill",
              "--device", str(args.device), "--cube-cores", str(cores)]
    report = {
        "schema": "private-ascend-indexer-r10-prefill/1",
        "device": device, "physical_aic": physical, "num_cores": cores,
        "peak_tflops_fp8": peak, "peak_gbps_hbm_nominal": bandwidth, "cases": {}, "p1_hbm": {},
    }
    rows = []
    failures = False
    for name in dict.fromkeys(args.cases):
        case = int(name[1:])
        directory = destination / name
        command = common + ["--case", str(case), "--output-dir", str(directory), "--variants", *VARIANTS[case],
                            "--warmup", str(args.warmup), "--repeat", str(args.repeat), "--inner", str(args.inner),
                            "--profile-repeat", str(args.profile_repeat)]
        rc = subprocess.run(command, check=False).returncode
        result = directory / "results.json"
        report["cases"][name] = {"returncode": rc, "results": str(result.relative_to(destination)) if result.is_file() else None}
        failures |= rc != 0
        if result.is_file():
            rows.extend(performance(json.loads(result.read_text(encoding="utf-8")), peak))

    if "P1" in report["cases"] and not args.no_memory:
        eligible = {row["variant"] for row in rows if row["case"] == "P1" and row["status"] == "passed"}
        for variant in VARIANTS[1]:
            directory = destination / f"P1-memory-{variant}"
            if variant not in eligible:
                report["p1_hbm"][variant] = {"status": "not_run", "reason": "accuracy not verified"}
                failures = True
                continue
            command = ["msprof", "op", f"--output={directory}", "--aic-metrics=Memory", "--kernel-name=main_kernel",
                       "--launch-count=1", "--warm-up=1", *common,
                       "--case", "1", "--output-dir", str(directory), "--variants", variant, "--launch-only"]
            try:
                subprocess.run(command, check=True, env={**os.environ, "TASK_QUEUE_ENABLE": "0"})
                report["p1_hbm"][variant] = hbm_summary(directory, bandwidth, cores)
            except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as error:
                report["p1_hbm"][variant] = {"status": "unavailable", "reason": str(error)}
                failures = True
    fields = ("case", "variant", "status", "task_us", "task_speedup", "event_us",
              "event_speedup", "cube_mfu_pct", "ascendc_differing_slots")
    with (destination / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (destination / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
