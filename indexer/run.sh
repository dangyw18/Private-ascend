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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "${PYTHON:-python3}" "$indexer_dir/bench.py" "$@"
fi
run_dir="${RUN_DIR:-$indexer_dir/measurements/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p -- "$run_dir"
if [[ -e "$run_dir/results.json" || -e "$run_dir/run.log" ]]; then
    printf 'Use a fresh RUN_DIR: %s\n' "$run_dir" >&2
    exit 1
fi
printf 'Indexer results directory: %s\n' "$run_dir"
"${PYTHON:-python3}" "$indexer_dir/bench.py" --output-dir "$run_dir" "$@" 2>&1 |
    tee "$run_dir/run.log"
