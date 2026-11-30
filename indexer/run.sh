#!/usr/bin/env bash
set -eo pipefail

indexer_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "$CANN_ENV" ]]; then
    source "$CANN_ENV"
elif [[ -z "$ASCEND_HOME_PATH" && -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -n "$TILELANG_ROOT" ]]; then
    export PYTHONPATH="$TILELANG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
export ASCEND_NPU_ARCH="${ASCEND_NPU_ARCH:-dav-3510}"
export TILELANG_DEFAULT_TARGET="${TILELANG_DEFAULT_TARGET:-ascend}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

if [[ "$#" -eq 0 || "${1:-}" == --r10 || "${1:-}" == --help || "${1:-}" == -h ]]; then
    if [[ "${1:-}" == --r10 ]]; then
        shift
    fi
    export PYTHONPATH="$indexer_dir/..${PYTHONPATH:+:$PYTHONPATH}"
    runner=( -m indexer.experiments.r10_suite )
else
    if [[ "${1:-}" == --legacy ]]; then
        shift
    fi
    runner=( "$indexer_dir/bench.py" )
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "${PYTHON:-python3}" "${runner[@]}" "$@"
fi
run_dir="${RUN_DIR:-$indexer_dir/measurements/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p -- "$run_dir"
if [[ -e "$run_dir/results.json" || -e "$run_dir/run.log" ]]; then
    printf 'Use a fresh RUN_DIR: %s\n' "$run_dir" >&2
    exit 1
fi
printf 'Indexer results directory: %s\n' "$run_dir"
"${PYTHON:-python3}" "${runner[@]}" --output-dir "$run_dir" "$@" 2>&1 |
    tee "$run_dir/run.log"
