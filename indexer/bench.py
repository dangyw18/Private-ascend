"""Compare the parent and pending FP8 variants against native ACLNN, P1–P8."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback
from datetime import datetime, timezone


CASE_NAMES = tuple(f"P{i}" for i in range(1, 9))
PREVIOUS_VARIANT = {
    "prefill-bounded": "prefill-packed",
    "prefill-vector": "prefill-bounded",
    "prefill-wide": "prefill-vector",
    "prefill-fma": "prefill-simd-select",
    "prefill-fma-retile": "prefill-fma",
    "prefill-core-loop36": "prefill-fma-retile",
    "prefill-pipe-store": "prefill-core-loop36",
    "prefill-pipe-mad": "prefill-core-loop36",
    "prefill-pipe-both": "prefill-core-loop36",
    "decode-compact16": "decode-vector",
    "decode-wide": "decode-compact16",
    "decode-simd-select": "decode-wide",
}
CSV_FIELDS = (
    "case", "batch", "rows", "keys", "ratio", "top", "provider", "strategy", "status",
    "bad_cpu_rows", "raw_index_diff", "sorted_index_diff", "mean_us", "median_us",
    "stdev_us", "speedup_vs_native", "speedup_vs_parent", "speedup_vs_previous",
    "score_mean_us", "topk_mean_us",
    "native_li_cores", "native_ld_aiv", "error",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help=argparse.SUPPRESS)
    parser.add_argument("--cases", nargs="+", choices=CASE_NAMES, default=CASE_NAMES)
    parser.add_argument("--device", type=int, default=0, help="Visible torch_npu device ordinal")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--inner", type=int, default=8, help="Launches in each event interval")
    parser.add_argument("--backend", choices=("all", "tilelang", "native"), default="all")
    parser.add_argument("--variants", nargs="+", help="TileLang providers to run for each selected case")
    parser.add_argument("--parent-only", action="store_true")
    parser.add_argument("--no-stage-timing", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or min(args.repeat, args.inner) < 1 or args.device < 0:
        parser.error("warmup and device must be nonnegative; repeat and inner must be positive")
    if args.compile_only and args.backend == "native":
        parser.error("compile-only applies to TileLang")
    if args.variants:
        if args.parent_only or args.backend == "native":
            parser.error("--variants requires TileLang and cannot be used with --parent-only")
        for case in args.cases:
            unsupported = set(args.variants) - set(tile_variants(int(case[1:]), False))
            if unsupported:
                parser.error(f"{case} does not support TileLang providers: {', '.join(sorted(unsupported))}")
        args.variants = tuple(dict.fromkeys(args.variants))
    return args


def command_output(*command):
    try:
        proc = subprocess.run(command, text=True, errors="replace", capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def provenance():
    root = Path(__file__).resolve().parent
    sources = sorted((*root.glob("*.py"), root / "run.sh"))
    tilelang_root = os.environ.get("TILELANG_ROOT")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "git_head": command_output("git", "-C", str(root), "rev-parse", "HEAD"),
        "tilelang_git": (
            command_output("git", "-C", tilelang_root, "rev-parse", "HEAD")
            if tilelang_root else None
        ),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "arch": os.environ.get("ASCEND_NPU_ARCH"),
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "cann_env": os.environ.get("CANN_ENV"),
        "cann_info": command_output("bisheng", "--version"),
        "acl_library_requested": os.environ.get("INDEXER_ACL_LIB", "libopapi_transformer.so"),
    }


def save(report, destination):
    json_tmp = destination / "results.json.tmp"
    json_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    json_tmp.replace(destination / "results.json")
    csv_tmp = destination / "summary.csv.tmp"
    with csv_tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for case in report["cases"]:
            for name, record in case["providers"].items():
                writer.writerow({
                    **case, **record, "provider": name, **record.get("timing", {}),
                    "score_mean_us": record.get("stages", {}).get("score", {}).get("mean_us"),
                    "topk_mean_us": record.get("stages", {}).get("topk", {}).get("mean_us"),
                    "native_li_cores": record.get("schedule", {}).get("li_cores"),
                    "native_ld_aiv": record.get("schedule", {}).get("ld_aiv"),
                })
    csv_tmp.replace(destination / "summary.csv")


def measure(torch, providers, args):
    launchers = list(providers.items())
    samples = {name: [] for name in providers}
    for _ in range(args.warmup):
        for _, launch in launchers:
            launch()
    torch.npu.synchronize()
    for repeat in range(args.repeat):
        start = repeat % len(launchers)
        for name, launch in launchers[start:] + launchers[:start]:
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            begin.record()
            for _ in range(args.inner):
                launch()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / args.inner)
    return {
        name: {
            "mean_us": statistics.fmean(times),
            "median_us": statistics.median(times),
            "stdev_us": statistics.stdev(times) if len(times) > 1 else 0,
            "min_us": min(times),
            "max_us": max(times),
            "samples_us": times,
        }
        for name, times in samples.items()
    }


def tile_variants(case, parent_only):
    if parent_only or case not in (2, 3, 6, 7, 8):
        return ("parent",)
    if case in (2, 3):
        prefill = (
            "parent", "prefill-pipeline", "prefill-packed", "prefill-bounded", "prefill-vector",
            "prefill-wide", "prefill-simd-select", "prefill-fma", "prefill-fma-retile",
        )
        if case == 2:
            return (*prefill, "prefill-core-loop36", "prefill-pipe-store", "prefill-pipe-mad", "prefill-pipe-both")
        return prefill
    return ("parent", "packed-decode", "decode-vector", "decode-compact16", "decode-wide", "decode-simd-select")


def record_error(record, stage, error):
    record.update(status=f"{stage}_error", error=f"{type(error).__name__}: {error}")
    traceback.print_exc()


def run_case(torch, fixture, builder, native, case, args, report_case):
    shape = fixture.CASES[case - 1]
    batch, rows, keys, ratio = shape
    top = min(keys, 512)
    report_case.update(
        case=f"P{case}", batch=batch, rows=rows, keys=keys, ratio=ratio, top=top, seed=441 + case,
        useful_qk_flops=2 * 32 * 128 * batch * sum(
            length for row in range(rows)
            if (length := (keys * ratio - rows + row + 1) // ratio) >= top
        ),
    )
    providers = report_case["providers"]
    cpu = None if args.compile_only else fixture.make_inputs(case)
    device = () if cpu is None else tuple(t.npu() for t in cpu)
    launches = {}
    native_call = None
    try:
        if native is not None:
            record = providers["native"] = {"strategy": "aclnnQuantLightningIndexerV2"}
            try:
                native_call = native.Baseline(*device, rows, keys, top, ratio, batch=batch)
                launches["native"] = native_call
            except Exception as error:
                record_error(record, "setup", error)
            else:
                try:
                    record["schedule"] = native_call.schedule_summary()
                except Exception as error:
                    record["schedule"] = {"status": "unavailable", "error": str(error)}
        if builder is not None:
            for name in args.variants or tile_variants(case, args.parent_only):
                record = providers[name] = {}
                try:
                    indexer = builder(*shape, variant=name)
                    record.update(strategy=indexer.strategy, status="compiled")
                    if cpu is not None:
                        launches[name] = indexer.bind(*device)
                except Exception as error:
                    record_error(record, "setup", error)
        if cpu is None:
            return

        outputs = {}
        for name, launch in launches.items():
            try:
                outputs[name] = launch().cpu().view(batch, rows, top).long()
            except Exception as error:
                record_error(providers[name], "launch", error)
        if not outputs:
            return

        bad_counts = fixture.check_reference(*cpu, tuple(outputs.values()), ratio)
        comparable = {}
        native_output = outputs.get("native")
        for (name, output), bad in zip(outputs.items(), bad_counts):
            record = providers[name]
            record.update(status="passed" if not bad else "cpu_reference_failed", bad_cpu_rows=bad)
            if name != "native" and native_output is not None:
                diff = int((output != native_output).sum())
                sorted_diff = int((output.sort().values != native_output.sort().values).sum())
                record.update(raw_index_diff=diff, sorted_index_diff=sorted_diff)
                if diff and not bad:
                    record["status"] = "native_index_mismatch"
            # Retain diagnostic timing for valid Top-K outputs with a raw order mismatch.
            if bad == 0:
                comparable[name] = launches[name]

        if comparable:
            for name, timing in measure(torch, comparable, args).items():
                providers[name]["timing"] = timing
        for name, launch in comparable.items():
            record = providers[name]
            if record["status"] == "passed" and name != "native":
                references = {"native": "native", "parent": "parent"}
                if name in PREVIOUS_VARIANT:
                    references["previous"] = PREVIOUS_VARIANT[name]
                if name == "prefill-simd-select":
                    references["previous"] = "prefill-wide" if case == 2 else "prefill-vector"
                for label, reference in references.items():
                    base = providers.get(reference, {})
                    if name != reference and base.get("status") == "passed":
                        mean = record["timing"]["mean_us"]
                        if mean > 0:
                            record[f"speedup_vs_{label}"] = base["timing"]["mean_us"] / mean
            if name != "native" and launch.select is not None and not args.no_stage_timing:
                try:
                    launch()
                    record["stages"] = measure(torch, {"score": launch.score, "topk": launch.select}, args)
                except Exception as error:
                    record["stage_timing_error"] = f"{type(error).__name__}: {error}"
                    traceback.print_exc()
    finally:
        if native_call is not None:
            native_call.close()


def main():
    args = parse_args()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "results.json").exists():
        raise SystemExit(f"Use a fresh output directory: {destination}")
    report = {
        "schema": "private-ascend-indexer-benchmark/1",
        "environment": provenance(),
        "protocol": {key: value for key, value in vars(args).items() if key != "output_dir"},
        "cases": [],
        "status": "running",
    }
    save(report, destination)
    failed = False
    try:
        import torch
        import torch_npu

        import cases as fixture

        environment = report["environment"]
        environment.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__))
        native = None
        builder = None
        if not args.compile_only:
            torch.npu.set_device(args.device)
            environment["npu_name"] = torch.npu.get_device_name(args.device)
            device_properties = getattr(torch.npu, "get_device_properties", None)
            properties = device_properties(args.device) if device_properties else None
            for key in ("total_memory", "multi_processor_count", "aicore_num"):
                value = getattr(properties, key, None)
                if isinstance(value, (int, str)):
                    environment[key] = value
            environment["npu_smi"] = command_output("npu-smi", "info")
            if args.backend != "tilelang":
                import native_acl as native

                try:
                    native.load_api()
                except (OSError, AttributeError) as error:
                    environment["native_error"] = str(error)
                    print(f"Native ACLNN unavailable: {error}", file=sys.stderr, flush=True)
                    failed = True
                    native = None
                else:
                    maps = Path("/proc/self/maps").read_text()
                    environment["loaded_acl_libraries"] = sorted({
                        line.split(maxsplit=5)[-1] for line in maps.splitlines()
                        if "libopapi" in line or "libnnopbase" in line
                    })
        if args.backend != "native":
            import tilelang
            from native_indexer import DenseNativeIndexer as builder

            environment.update(
                tilelang=str(getattr(tilelang, "__version__", "unknown")),
                tilelang_file=str(tilelang.__file__),
            )

        expected_status = "compiled" if args.compile_only else "passed"
        for name in dict.fromkeys(args.cases):
            case = {"case": name, "providers": {}}
            report["cases"].append(case)
            try:
                run_case(torch, fixture, builder, native, int(name[1:]), args, case)
            except Exception as error:
                record_error(case, "case", error)
            providers = case["providers"]
            if not providers or case.get("error") or any(
                record.get("status") != expected_status for record in providers.values()
            ):
                failed = True
            save(report, destination)
            print(name, {n: p.get("status") for n, p in providers.items()}, flush=True)
    except Exception as error:
        report["fatal_error"] = f"{type(error).__name__}: {error}"
        failed = True
        traceback.print_exc()
    report["status"] = "incomplete" if failed else ("compiled" if args.compile_only else "passed")
    save(report, destination)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
