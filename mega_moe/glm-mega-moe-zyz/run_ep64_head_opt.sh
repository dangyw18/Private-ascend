#!/usr/bin/env bash
# Single-node entrypoint for 8-node (64-card EP64) B0 vs B1 (ScalarDispPub) vs B3 (Coop48 Blk0..1) vs B3b (Coop48 Blk0) Head-Opt A/B test.
#
# Quick usage inside the green-zone container (glmx-cann93):
#   1) 10s preflight check on Node 0 (CPU-only, zero NPU lock):
#        bash run_ep64_head_opt.sh --check
#   2) Optional offline precompile on each node:
#        bash run_ep64_head_opt.sh --precompile
#   3) Launch on all 8 nodes simultaneously (after `source /home/z00957040/setenv/parallel.sh`):
#        NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh
#
# Optional env vars:
#   MODE=both|sglang|rmsnorm      (default: both — tests both 208.47us SGLang+GLM and 210.28us RMSNorm)
#   VARIANTS=all|b0,b3            (default: all — subset of b0,b1,b3,b3b)
#   INCLUDE_ASCENDC=0|1           (default: 0 — set 1 to also benchmark native AscendC URMA)
#   ROUTING=uniform|skew          (default: uniform)
#   TOKENS=96                     (default: 96)
#   WARMUPS=3  TESTS=8            (default: 3 / 8)
#   NNODES=8  LOCAL_WORLD_SIZE=8  MASTER_PORT=29865
#   OUT_DIR=<dir>                 (default: ./ep64_head_opt_out)
#   TILELANG_PATH=<dir>           (optional: path to tilelang repo root with build/lib)
#   EXTRA_ARGS="--no-trace"       (forwarded to bench_ep64_head_opt.py)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

MODE_ACTION="run"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)      MODE_ACTION="check"; shift ;;
    --precompile) MODE_ACTION="precompile"; shift ;;
    *)            PASSTHROUGH+=("$1"); shift ;;
  esac
done

# 1. Auto-source CANN if ASCEND_HOME_PATH is not already configured
if [[ -z "${ASCEND_HOME_PATH:-}" ]] || [[ ! -x "${ASCEND_HOME_PATH}/bin/bisheng" ]]; then
  for cand in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/cann-9.3.0/set_env.sh \
    /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh \
    /usr/local/Ascend/cann/set_env.sh; do
    if [[ -f "${cand}" ]]; then
      set +u
      # shellcheck disable=SC1090
      source "${cand}"
      set -u
      break
    fi
  done
fi

# 2. Configure PYTHONPATH
_PREPEND_PY=""
if [[ -n "${DEEP_GEMM_PATH:-}" ]]; then
  _PREPEND_PY="${DEEP_GEMM_PATH}:"
fi
if [[ -n "${TILELANG_PATH:-}" ]]; then
  _PREPEND_PY="${_PREPEND_PY}${TILELANG_PATH}:"
elif [[ -d "${REPO_ROOT}/build/lib" ]]; then
  mkdir -p "${REPO_ROOT}/build/tvm"
  _PREPEND_PY="${_PREPEND_PY}${REPO_ROOT}:"
elif [[ -d "/home/z00957040/code/tilelang/build/lib" ]]; then
  _PREPEND_PY="${_PREPEND_PY}/home/z00957040/code/tilelang:"
fi
export PYTHONPATH="${_PREPEND_PY}${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# 3. Runtime, HCCL & node-local cache/tmp defaults
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
_LOCAL_BASE="/home/${USER:-root}"
if [[ ! -w "${_LOCAL_BASE}" ]]; then
  _LOCAL_BASE="/tmp"
fi
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-${_LOCAL_BASE}/tl_local_cache}"
export TMPDIR="${TMPDIR:-${_LOCAL_BASE}/tl_local_tmp}"
mkdir -p "${TILELANG_CACHE_DIR}" "${TMPDIR}"

# 4. Auto-probe GCC 11/12/13 header compatibility for bisheng (deep_gemm/TileLang --cce-aicore-only -std=c++20)
_BISHENG_CXX20_STATUS="skipped"
if command -v bisheng >/dev/null 2>&1; then
  _probe_src="${TMPDIR}/tl_bisheng_probe_$$.asc"
  _probe_obj="${TMPDIR}/tl_bisheng_probe_$$.o"
  printf '#include <utility>\n#include <type_traits>\nstatic_assert(sizeof(std::pair<int,int>) > 0);\n' > "${_probe_src}"
  if bisheng --npu-arch=dav-3510 --cce-aicore-only -std=c++20 "${_probe_src}" -o "${_probe_obj}" >/dev/null 2>&1; then
    _BISHENG_CXX20_STATUS="OK (default)"
  elif [[ -z "${CPLUS_INCLUDE_PATH:-}" ]]; then
    _BISHENG_CXX20_STATUS="FAIL (default GCC 13 stl_pair.h; no GCC 11/12/10 headers found)"
    for _gcc_ver in 11 12 10; do
      if [[ -d "/usr/include/c++/${_gcc_ver}" ]]; then
        _cand_inc="/usr/include/c++/${_gcc_ver}"
        if [[ -d "/usr/include/aarch64-linux-gnu/c++/${_gcc_ver}" ]]; then
          _cand_inc="${_cand_inc}:/usr/include/aarch64-linux-gnu/c++/${_gcc_ver}"
        elif [[ -d "/usr/include/x86_64-linux-gnu/c++/${_gcc_ver}" ]]; then
          _cand_inc="${_cand_inc}:/usr/include/x86_64-linux-gnu/c++/${_gcc_ver}"
        fi
        if CPLUS_INCLUDE_PATH="${_cand_inc}" bisheng --npu-arch=dav-3510 --cce-aicore-only -std=c++20 "${_probe_src}" -o "${_probe_obj}" >/dev/null 2>&1; then
          export CPLUS_INCLUDE_PATH="${_cand_inc}"
          _BISHENG_CXX20_STATUS="OK (auto-switched to GCC ${_gcc_ver} headers)"
          break
        fi
      fi
    done
    if [[ -z "${CPLUS_INCLUDE_PATH:-}" ]]; then
      echo "[WARN] bisheng --cce-aicore-only -std=c++20 failed on <utility> (GCC 13 stl_pair.h), and no working GCC 11/12/10 headers found in /usr/include/c++/" >&2
    fi
  else
    _BISHENG_CXX20_STATUS="FAIL (with user CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH})"
  fi
  rm -f "${_probe_src}" "${_probe_obj}"
fi

BENCH_MODE="${MODE:-both}"
VARIANTS="${VARIANTS:-all}"
INCLUDE_ASCENDC="${INCLUDE_ASCENDC:-0}"
ROUTING="${ROUTING:-uniform}"
TOKENS="${TOKENS:-96}"
WARMUPS="${WARMUPS:-3}"
TESTS="${TESTS:-8}"

ASCENDC_FLAG=()
if [[ "${INCLUDE_ASCENDC}" == "1" ]]; then
  ASCENDC_FLAG+=(--include-ascendc)
fi

# 5. Preflight check mode (CPU-only, zero NPU lock)
if [[ "${MODE_ACTION}" == "check" ]]; then
  echo "=== [EP64 HEAD-OPT PREFLIGHT CHECK] host=$(hostname) ==="
  echo "  SCRIPT_DIR         = ${SCRIPT_DIR}"
  echo "  ASCEND_HOME_PATH   = ${ASCEND_HOME_PATH:-<unset>}"
  echo "  bisheng            = $(command -v bisheng || echo MISSING)"
  echo "  CPLUS_INCLUDE_PATH = ${CPLUS_INCLUDE_PATH:-<default>}"
  echo "  bisheng C++20      = ${_BISHENG_CXX20_STATUS}"
  echo "  TILELANG_CACHE_DIR = ${TILELANG_CACHE_DIR}"
  echo "  TMPDIR             = ${TMPDIR}"
  echo "  RUN_NODE_ID        = ${RUN_NODE_ID:-<unset>}"
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - <<'PY'
import sys
for mod in ("torch", "torch_npu", "deep_gemm", "tilelang"):
    try:
        m = __import__(mod)
        print(f"  [OK]   import {mod:<10s} -> {getattr(m, '__file__', 'builtin')}")
    except Exception as e:
        print(f"  [FAIL] import {mod:<10s} -> {e}")
        sys.exit(2)
import tilelang_mega_moe_stage4 as s4
s4.ensure_urma_lib()
print(f"  [OK]   URMA helper -> {s4.TL_URMA_SO_PATH}")
print("\n=== PREFLIGHT PASSED: Ready for EP64 B0/B2/B3 Head-Opt A/B! ===")
PY
  exit 0
fi

NNODES="${NNODES:-8}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RUN_NODE_ID:-${RANK:-0}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29865}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/ep64_head_opt_out}"
mkdir -p "${OUT_DIR}"

if [[ "${MODE_ACTION}" == "precompile" ]]; then
  echo "=== [EP64 HEAD-OPT PRECOMPILE] mode=${BENCH_MODE} T=${TOKENS} -> ${TILELANG_CACHE_DIR} ==="
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u "${SCRIPT_DIR}/bench_ep64_head_opt.py" \
    --num-nodes "${NNODES}" \
    --local-world-size "${LOCAL_WORLD_SIZE}" \
    --tokens "${TOKENS}" \
    --mode "${BENCH_MODE}" \
    --variants "${VARIANTS}" \
    --precompile-only \
    ${EXTRA_ARGS:-} \
    "${PASSTHROUGH[@]}"
  exit 0
fi

if [[ -z "${MASTER_ADDR}" ]]; then
  echo "[ERROR] MASTER_ADDR is required! Example (green zone):"
  echo "  NODE_RANK=\$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh"
  exit 1
fi

LOG_FILE="${OUT_DIR}/ep64_head_opt_node${NODE_RANK}.log"

echo "=== [EP64 HEAD-OPT RUN] node_rank=${NODE_RANK}/${NNODES} master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) ==="
echo "    mode=${BENCH_MODE} variants=${VARIANTS} include_ascendc=${INCLUDE_ASCENDC} routing=${ROUTING} T=${TOKENS} warmups=${WARMUPS} tests=${TESTS}"
echo "    out_dir=${OUT_DIR} | log=${LOG_FILE}"

# shellcheck disable=SC2086
python3 -u "${SCRIPT_DIR}/bench_ep64_head_opt.py" \
  --node-rank "${NODE_RANK}" \
  --num-nodes "${NNODES}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --tokens "${TOKENS}" \
  --mode "${BENCH_MODE}" \
  --variants "${VARIANTS}" \
  ${ASCENDC_FLAG[@]+"${ASCENDC_FLAG[@]}"} \
  --routing "${ROUTING}" \
  --warmups "${WARMUPS}" \
  --tests "${TESTS}" \
  --out-dir "${OUT_DIR}" \
  ${EXTRA_ARGS:-} \
  "${PASSTHROUGH[@]}" 2>&1 | tee "${LOG_FILE}"

if [[ "${NODE_RANK}" == "0" ]] && [[ -f "${OUT_DIR}/ep64_head_opt_summary.md" ]]; then
  echo ""
  echo "====================================================================="
  echo "DONE! B0/B2/B3 Head-Opt A/B results on Node 0:"
  echo "  1) ${OUT_DIR}/ep64_head_opt_summary.md"
  echo "  2) ${OUT_DIR}/ep64_head_opt_results.json"
  echo "  3) ${LOG_FILE}"
  echo "====================================================================="
fi
