"""A/B test for dense prefill candidates against native V2."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import tilelang
import torch
import torch_npu

from .. import bench, cases, native_acl
from ..indexer_fwd.run import profile_tasks
from ..indexer_fwd.prefill import prefill_kernel


OPTIONS = {
    "r8": {},
    "resident": {"resident_scales": True},
    "simd-prefix": {"simd_prefix": True},
    "combined": {"resident_scales": True, "simd_prefix": True},
    "skip-short": {"skip_short_setup": True},
    "resident-skip-short": {"resident_scales": True, "skip_short_setup": True},
    "rotate-batches": {"rotate_batches": True},
    "r10-full": {"resident_scales": True, "skip_short_setup": True, "rotate_batches": True},
    "r11-v1": {"vf_rows": 4},
    "resident-v1": {"resident_scales": True, "vf_rows": 4},
    "skip-short-v1": {"skip_short_setup": True, "vf_rows": 4},
    "resident-skip-short-v1": {"resident_scales": True, "skip_short_setup": True, "vf_rows": 4},
    "rotate-batches-v1": {"rotate_batches": True, "vf_rows": 4},
    "r11-full": {"resident_scales": True, "skip_short_setup": True, "rotate_batches": True, "vf_rows": 4},
}


def prepare(case, device, cube_cores):
    shape = cases.CASES[case - 1]
    batch, rows, keys, _ = shape
    top = min(keys, 512)
    physical = torch.npu.get_device_properties(device).multi_processor_count // 2
    if cube_cores is not None and not 1 <= cube_cores <= physical:
        raise ValueError(f"--cube-cores must be between 1 and the detected {physical} AICs")
    cpu = cases.make_inputs(case)
    tensors = tuple(t.npu() for t in cpu)
    q, k, qs, ks, w = tensors
    flat = q.view(-1, 128), k.view(-1, 128), qs.view(-1, 32), ks.view(-1), w.view(-1, 32)
    return shape, top, min(cube_cores or physical, batch * rows // 8), cpu, tensors, flat


def bind(shape, top, cores, flat, variant):
    batch, rows, _, _ = shape
    kernel = tilelang.compile(prefill_kernel(*shape, top, cores, **OPTIONS[variant]), target="ascend")
    result = torch.empty((batch, rows, 1, top), dtype=torch.int32, device=flat[0].device)
    return kernel, result, partial(kernel, *flat, result.view(-1, top))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--case", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cube-cores", type=int)
    parser.add_argument("--variants", nargs="+", choices=OPTIONS, default=["r8", "resident", "simd-prefix", "combined"])
    parser.add_argument("--launch-only", action="store_true", help="One variant for msprof op")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--inner", type=int, default=12)
    parser.add_argument("--profile-repeat", type=int, default=10)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    shape, top, cores, cpu, tensors, flat = prepare(args.case, args.device, args.cube_cores)

    if args.launch_only:
        if len(args.variants) != 1:
            parser.error("--launch-only requires one variant")
        _, _, launch = bind(shape, top, cores, flat, args.variants[0])
        torch.npu.synchronize()
        for _ in range(3):
            launch()
            torch.npu.synchronize()
        return

    args.output_dir.mkdir(parents=True, exist_ok=False)
    batch, rows, keys, ratio = shape
    native = native_acl.Baseline(*tensors, rows, keys, top, ratio=ratio, batch=batch)
    measured = {}
    try:
        native_output = native().cpu().squeeze(2)
        launches = {"ascendc": native}
        for variant in args.variants:
            try:
                kernel, out, launch = bind(shape, top, cores, flat, variant)
            except Exception as error:
                if variant == "r8":
                    raise
                lines = str(error).strip().splitlines()
                message = f"{type(error).__name__}: {lines[-1]}" if lines else type(error).__name__
                measured[variant] = {"status": "compile_error", "error": message}
                print(f"{variant} {message}", flush=True)
                continue
            (args.output_dir / f"{variant}.asc").write_text(kernel.get_kernel_source(), encoding="utf-8")
            launch()
            actual = out.cpu().squeeze(2)
            bad = cases.check_reference(*cpu, (actual, native_output), ratio)
            diff = int((actual != native_output).sum())
            measured[variant] = {"bad_cpu_rows": bad, "ascendc_differing_slots": diff}
            if any(bad) or diff:
                if variant == "r8":
                    raise RuntimeError(f"{variant} did not match the reference: {measured[variant]}")
                measured[variant]["status"] = "accuracy_error"
                print(f"{variant} failed exact comparison: {measured[variant]}", flush=True)
                continue
            measured[variant]["status"] = "passed"
            launches[variant] = launch
            print(f"P{args.case} {variant}: CPU and AscendC exact", flush=True)
        # Alternate providers in one DUT process. Repeat the full timing as an independent series.
        trials = [bench.measure(torch, launches, args) for _ in range(2)]
        source_root = Path(__file__).resolve().parents[1]
        sources = (Path(__file__), source_root / "indexer_fwd/prefill.py", source_root / "indexer_fwd/selection.py")
        report = {
            "case": f"P{args.case}", "shape": shape, "top": top, "cores": cores,
            "device": torch.npu.get_device_name(args.device), "provenance": bench.provenance(),
            "detected_aic": torch.npu.get_device_properties(args.device).multi_processor_count // 2,
            "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sources},
            "settings": {"warmup": args.warmup, "repeat": args.repeat, "inner": args.inner,
                         "profile_repeat": args.profile_repeat},
            "variants": measured, "event_trials": trials,
        }
        result_path = args.output_dir / "results.json"
        result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.profile_repeat:
            profile_tasks(
                torch, torch_npu.profiler,
                [(measured.setdefault(name, {}), name, launch, 1) for name, launch in launches.items()],
                args.output_dir / "level0", args.profile_repeat,
            )
            result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        native.close()


if __name__ == "__main__":
    main()
