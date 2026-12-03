#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
indexer_dir="$(cd -- "$script_dir/.." && pwd)"
repo_root="$(cd -- "$indexer_dir/.." && pwd)"

if [[ -n "${CANN_ENV:-}" ]]; then
    # shellcheck disable=SC1090
    source "$CANN_ENV"
elif [[ -z "${ASCEND_HOME_PATH:-}" && -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

if [[ -n "${TILELANG_ROOT:-}" ]]; then
    export PYTHONPATH="$TILELANG_ROOT:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
fi

export ASCEND_NPU_ARCH="${ASCEND_NPU_ARCH:-dav-3510}"
export TILELANG_DEFAULT_TARGET="${TILELANG_DEFAULT_TARGET:-ascend}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export TILELANG_DISABLE_CACHE="${TILELANG_DISABLE_CACHE:-0}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$indexer_dir/.tilelang_cache_950pr}"

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-0}"
NUM_CORES="${NUM_CORES:-28}"
WORKERS="${WORKERS:-8}"
REPEATS="${REPEATS:-5}"
OPERATORS="${OPERATORS:-decode prefill prefill_fast_fp16 prefill_scale_fp8}"

perf_root="$indexer_dir/performances"
run_id="${RUN_ID:-950pr-$(date -u +%Y%m%dT%H%M%SZ)}"
out_dir="${RUN_DIR:-$perf_root/$run_id}"
mkdir -p -- "$out_dir" "$TILELANG_CACHE_DIR"

read -r -a op_args <<< "$OPERATORS"

echo "=== [1/2] Parallel CPU Pre-compile (${NUM_CORES} AIC, ${WORKERS} workers) ==="
"$PYTHON" -m indexer.indexer_fwd.bench_950pr \
    --compile-only \
    --cube-cores "$NUM_CORES" \
    --workers "$WORKERS" \
    --operators "${op_args[@]}" \
    "$@" 2>&1 | tee "$out_dir/compile.log"

echo "=== [2/2] NPU Full Benchmark -> $out_dir ==="
extra_args=()
if [[ -n "${PEAK_TFLOPS:-}" ]]; then
    extra_args+=(--peak-tflops "$PEAK_TFLOPS")
fi
if [[ -n "${HBM_GBPS:-}" ]]; then
    extra_args+=(--hbm-gbps "$HBM_GBPS")
fi
if [[ "${SKIP_ASCENDC:-0}" == "1" ]]; then
    extra_args+=(--skip-ascendc)
fi

"$PYTHON" -m indexer.indexer_fwd.bench_950pr \
    --device "$DEVICE" \
    --cube-cores "$NUM_CORES" \
    --repeats "$REPEATS" \
    --operators "${op_args[@]}" \
    --output-dir "$out_dir" \
    --update-latest \
    "${extra_args[@]}" \
    "$@" 2>&1 | tee "$out_dir/run.log"

echo ""
echo "Results saved to:"
echo "  Summary (MD)  : $out_dir/summary.md  (also copied to $perf_root/latest_summary.md)"
echo "  Summary (CSV) : $out_dir/summary.csv (also copied to $perf_root/latest_summary.csv)"
echo "  Full JSON     : $out_dir/results.json"
