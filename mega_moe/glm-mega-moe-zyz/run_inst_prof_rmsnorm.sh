#!/usr/bin/env bash
# Turnkey 8-node (64-card EP64) Instruction-Unit Timeline Profiler for the RMSNorm Branch
# (following ascend-kernel-timeline-prof v3/v4 5 Golden Rules: 16B packed events, outer full + inner
#  sampled K-loop, dual sync_mode 0/1, 3-launch hardware-aligned capture, P2P gather -> Perfetto JSON).
#
# Quick usage inside the green-zone container (glmx-cann93):
#   1) 10s CPU-only preflight check on Node 0 (zero NPU lock):
#        bash run_inst_prof_rmsnorm.sh --check
#   2) Optional CPU-only offline precompile on each node (zero NPU lock):
#        VARIANT=b3 bash run_inst_prof_rmsnorm.sh --precompile
#   3) Capture 64-card RMSNorm timeline on all 8 nodes simultaneously:
#        NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_inst_prof_rmsnorm.sh
#      (Switch variant with VARIANT=b0|b1|b3|b3b; switch pipe_sync with SYNC_MODE=1)
#
# Key env vars:
#   VARIANT=b3|b0|b1|b3b          (default: b3 — 16:48 Coop48 + ScalarDispPub; b0 = clean E2 Base)
#   SYNC_MODE=0|1                 (default: 0 = overlap true wall-clock; 1 = pipe_sync isolated pipe cycles)
#   TOKENS=96  ROUTING=uniform    (default: T=96, uniform)
#   DISPATCH_URMA_EXPERTS=2       (default: 2 — E<2 Selective Dispatch URMA)
#   K_SAMPLE_TASKS=2              (default: 2 — <3% instrumentation distortion)
#   COMPARE_UNPROF=1|0            (default: 1 — measures exact unprof vs prof overhead %)
#   WARMUPS=3  TESTS=6            (default: 3 / 6)
#   NNODES=8  LOCAL_WORLD_SIZE=8  MASTER_ADDR=141.61.141.14  MASTER_PORT=29883
#   OUT_DIR=<dir>                 (default: ./inst_prof_rmsnorm_<variant>_<overlap|pipesync>_du2)
#   TILELANG_PATH=<dir>           (optional: path to tilelang repo root with build/lib)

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

# 3. Runtime, HCCL & isolated node-local cache/tmp defaults (Golden Rule #1)
if [[ -n "${HCCL_SOCKET_IFNAME:-}" ]]; then export HCCL_SOCKET_IFNAME; fi
if [[ -n "${GLOO_SOCKET_IFNAME:-}" ]]; then export GLOO_SOCKET_IFNAME; fi
if [[ -n "${TP_SOCKET_IFNAME:-}" ]]; then export TP_SOCKET_IFNAME; fi
if [[ -n "${NODE_IP:-}" ]]; then
  export HCCL_IF_IP="${HCCL_IF_IP:-${NODE_IP}}"
fi
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
_LOCAL_BASE="/home/${USER:-root}"
if [[ ! -w "${_LOCAL_BASE}" ]]; then
  _LOCAL_BASE="/tmp"
fi
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-${_LOCAL_BASE}/tl_inst_prof_rmsnorm_cache}"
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

VARIANT="${VARIANT:-b3}"
SYNC_MODE="${SYNC_MODE:-0}"
TOKENS="${TOKENS:-96}"
ROUTING="${ROUTING:-uniform}"
DISPATCH_URMA_EXPERTS="${DISPATCH_URMA_EXPERTS:-2}"
K_SAMPLE_TASKS="${K_SAMPLE_TASKS:-2}"
COMPARE_UNPROF="${COMPARE_UNPROF:-1}"
WARMUPS="${WARMUPS:-3}"
TESTS="${TESTS:-6}"
NNODES="${NNODES:-8}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-141.61.141.14}"
MASTER_PORT="${MASTER_PORT:-29883}"

SYNC_TAG="overlap"
if [[ "${SYNC_MODE}" == "1" ]]; then
  SYNC_TAG="pipesync"
fi
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/inst_prof_rmsnorm_${VARIANT}_${SYNC_TAG}_du${DISPATCH_URMA_EXPERTS}}"

COMMON_ARGS=(
  --num-nodes "${NNODES}"
  --local-world-size "${LOCAL_WORLD_SIZE}"
  --tokens "${TOKENS}"
  --mode "${ROUTING}"
  --variant "${VARIANT}"
  --combine-urma
  --dispatch-urma
  --dispatch-urma-experts "${DISPATCH_URMA_EXPERTS}"
  --sync-mode "${SYNC_MODE}"
  --k-sample-tasks "${K_SAMPLE_TASKS}"
  --warmups "${WARMUPS}"
  --tests "${TESTS}"
  --out-dir "${OUT_DIR}"
)
if [[ "${COMPARE_UNPROF}" == "1" ]]; then
  COMMON_ARGS+=(--compare-unprof)
fi

# 5. Preflight check mode (CPU-only, zero NPU lock)
if [[ "${MODE_ACTION}" == "check" ]]; then
  echo "=== [RMSNORM INST-PROF PREFLIGHT CHECK] host=$(hostname) ==="
  echo "  SCRIPT_DIR         = ${SCRIPT_DIR}"
  echo "  ASCEND_HOME_PATH   = ${ASCEND_HOME_PATH:-<unset>}"
  echo "  bisheng            = $(command -v bisheng || echo MISSING)"
  echo "  CPLUS_INCLUDE_PATH = ${CPLUS_INCLUDE_PATH:-<default>}"
  echo "  bisheng C++20      = ${_BISHENG_CXX20_STATUS}"
  echo "  TILELANG_CACHE_DIR = ${TILELANG_CACHE_DIR}"
  echo "  VARIANT / SYNC     = ${VARIANT} / ${SYNC_MODE} (${SYNC_TAG})"
  echo "  OUT_DIR            = ${OUT_DIR}"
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
PY
  echo "=== PREFLIGHT PASSED ==="
  exit 0
fi

# 6. Offline CPU-only precompile mode (zero NPU lock)
if [[ "${MODE_ACTION}" == "precompile" ]]; then
  echo "=== [RMSNORM INST-PROF PRECOMPILE] variant=${VARIANT} sync=${SYNC_MODE} (${SYNC_TAG}) cache=${TILELANG_CACHE_DIR} ==="
  python3 -u "${SCRIPT_DIR}/bench_ep64_inst_prof.py" \
    "${COMMON_ARGS[@]}" \
    --precompile-only \
    "${PASSTHROUGH[@]}"
  exit 0
fi

# 7. Launch 8-node 64-card RMSNorm timeline capture (no --sglang => has_rms_norm=True)
mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/prof_node${NODE_RANK}.log"
echo "=== [RMSNORM INST-PROF v4] node_rank=${NODE_RANK}/${NNODES} variant=${VARIANT} sync=${SYNC_MODE}(${SYNC_TAG}) master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) ==="
echo "    out_dir=${OUT_DIR} | log=${LOG_FILE}"

python3 -u "${SCRIPT_DIR}/bench_ep64_inst_prof.py" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  "${COMMON_ARGS[@]}" \
  "${PASSTHROUGH[@]}" 2>&1 | tee "${LOG_FILE}"
