#!/usr/bin/env bash
# Single-node entrypoint for 8-node (64-card EP64) 10-shape x 3-group Mega-MoE Performance Matrix:
#   T in [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]  (batch=1,2,4,8,16 x seq_len=4,6,8)
#   Compares AscendC URMA vs TileLang E2_B0 vs TileLang E2_B3 (all RMSNorm by default) -> 30 results + MFU% / BWU%.
#
# Quick usage inside the green-zone container (glmx-cann93):
#   1) 10s preflight check on Node 0 (CPU-only, zero NPU lock):
#        DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma bash run_ep64_matrix.sh --check
#   2) Optional offline precompile on each node (4 kernels: E2_B0 & E2_B3 x cap=96 & cap=128):
#        bash run_ep64_matrix.sh --precompile
#   3) Launch on all 8 nodes simultaneously (after `source /home/z00957040/setenv/parallel.sh`):
#        DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma EXTRA_ARGS="--require-ascendc-urma" \
#          NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh
#
# Optional env vars:
#   MODE=rmsnorm|sglang           (default: rmsnorm — all 3 groups with RMSNorm enabled)
#   ROUTING=uniform|skew          (default: uniform)
#   WARMUPS=3  TESTS=8            (msprof warmups & repeat count)
#   NNODES=8  LOCAL_WORLD_SIZE=8  MASTER_PORT=29863
#   OUT_DIR=<dir>                 (default: ./ep64_matrix_out)
#   DEEP_GEMM_PATH=<dir>          (optional: path to URMA-enabled DeepGEMM-Ascend build)
#   TILELANG_PATH=<dir>           (optional: path to tilelang repo root with build/lib)
#   EXTRA_ARGS="..."              (forwarded to bench_ep64_matrix.py)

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

# 2. Configure PYTHONPATH: honor DEEP_GEMM_PATH / TILELANG_PATH, then local repo build or green-zone tilelang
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

# 3. Runtime, HCCL & node-local cache/tmp defaults (avoid NFS SIGBUS and /tmp exhaustion)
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
#    GCC 13's <utility> (bits/stl_pair.h:416) fails under bisheng 15 C++20; switch CPLUS_INCLUDE_PATH to GCC 11/12/10 if present.
#    Note: ensure_urma_lib() explicitly strips CPLUS_INCLUDE_PATH before invoking host g++.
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

BENCH_MODE="${MODE:-rmsnorm}"
ROUTING="${ROUTING:-uniform}"
WARMUPS="${WARMUPS:-3}"
TESTS="${TESTS:-8}"

# 5. Preflight check mode (CPU-only, zero NPU lock)
if [[ "${MODE_ACTION}" == "check" ]]; then
  echo "=== [EP64 MATRIX PREFLIGHT CHECK] host=$(hostname) ==="
  echo "  SCRIPT_DIR         = ${SCRIPT_DIR}"
  echo "  ASCEND_HOME_PATH   = ${ASCEND_HOME_PATH:-<unset>}"
  echo "  bisheng            = $(command -v bisheng || echo MISSING)"
  echo "  g++                = $(command -v g++ || echo MISSING)"
  echo "  CPLUS_INCLUDE_PATH = ${CPLUS_INCLUDE_PATH:-<default>}"
  echo "  bisheng C++20      = ${_BISHENG_CXX20_STATUS}"
  echo "  TILELANG_CACHE_DIR = ${TILELANG_CACHE_DIR}"
  echo "  TMPDIR             = ${TMPDIR}"
  echo "  RUN_NODE_ID        = ${RUN_NODE_ID:-<unset>}"
  echo "  HCCL_SOCKET_IFNAME = ${HCCL_SOCKET_IFNAME:-<auto>}"
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - <<'PY'
import inspect, sys
def check(mod):
    try:
        m = __import__(mod)
        print(f"  [OK]   import {mod:<12s} -> {getattr(m, '__file__', 'builtin')}")
        return m
    except Exception as e:
        print(f"  [FAIL] import {mod:<12s} -> {e}")
        return None

check("torch")
check("torch_npu")
dg = check("deep_gemm")
if dg is not None:
    has_symm = hasattr(dg, "SymmBuffer") and hasattr(dg, "_C")
    has_mm = hasattr(dg, "fp8_fp4_mega_moe")
    has_urma = False
    if has_mm:
        try:
            sig_mm = inspect.signature(dg.fp8_fp4_mega_moe)
            print(f"         fp8_fp4_mega_moe sig: {sig_mm}")
            has_urma = any(k in sig_mm.parameters for k in ("combine_urma", "urma_combine", "use_urma", "enable_urma", "urma", "combine_mode"))
        except Exception:
            pass
    if has_symm:
        try:
            sig_sb = inspect.signature(dg.SymmBuffer.__init__)
            print(f"         SymmBuffer.__init__ : {sig_sb}")
            if any(k in sig_sb.parameters for k in ("combine_urma", "urma_combine", "use_urma", "enable_urma", "urma", "rank_hosts", "host_ids", "hosts")):
                has_urma = True
        except Exception:
            pass
        c_sb_attrs = [a for a in dir(dg._C.SymmBuffer) if not a.startswith("__")]
        print(f"         _C.SymmBuffer attrs : {c_sb_attrs}")
        if "init_urma" in c_sb_attrs:
            has_urma = True
    from pathlib import Path
    dg_c_file = getattr(getattr(dg, "_C", None), "__file__", "") or ""
    dg_urma_hpp = Path(dg.__file__).resolve().parent / "include" / "deep_gemm" / "comm" / "urma.hpp"
    c_has_urma_sym = False
    if dg_c_file and Path(dg_c_file).is_file():
        try:
            c_has_urma_sym = b"UrmaChannels" in Path(dg_c_file).read_bytes()
        except Exception:
            pass
    if dg_urma_hpp.is_file() and c_has_urma_sym:
        has_urma = True
    print(f"         _C binary           : {dg_c_file}")
    print(f"         C++ auto-URMA       : urma.hpp={dg_urma_hpp.is_file()} UrmaChannels_sym={c_has_urma_sym}")
    print(f"         deep_gemm SymmBuffer={has_symm} fp8_fp4_mega_moe={has_mm} AscendC_URMA_detected={has_urma}")
tl = check("tilelang")
if tl is None:
    print("\n[ACTION NEEDED] `tilelang` not found. Set TILELANG_PATH=/path/to/tilelang (with build/lib).")
    sys.exit(2)
try:
    import tilelang_mega_moe_stage4 as s4
    s4.ensure_urma_lib()
    print(f"  [OK]   URMA helper compiled/loaded -> {s4.TL_URMA_SO_PATH}")
except Exception as e:
    print(f"  [FAIL] URMA helper build -> {e}")
    sys.exit(3)
print("\n=== PREFLIGHT PASSED: Ready for EP64 10-shape x 3-group (AscendC URMA vs E2_B0 vs E2_B3) matrix! ===")
PY
  exit 0
fi

NNODES="${NNODES:-8}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RUN_NODE_ID:-${RANK:-0}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29863}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/ep64_matrix_out}"
mkdir -p "${OUT_DIR}"

if [[ "${MODE_ACTION}" == "precompile" ]]; then
  echo "=== [EP64 MATRIX PRECOMPILE] mode=${BENCH_MODE} -> ${TILELANG_CACHE_DIR} ==="
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u "${SCRIPT_DIR}/bench_ep64_matrix.py" \
    --num-nodes "${NNODES}" \
    --local-world-size "${LOCAL_WORLD_SIZE}" \
    --mode "${BENCH_MODE}" \
    --precompile-only \
    "${PASSTHROUGH[@]}"
  exit 0
fi

if [[ -z "${MASTER_ADDR}" ]]; then
  echo "[ERROR] MASTER_ADDR is required! Example (green zone):"
  echo "  NODE_RANK=\$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh"
  exit 1
fi

LOG_FILE="${OUT_DIR}/ep64_matrix_node${NODE_RANK}.log"

echo "=== [EP64 MATRIX RUN] node_rank=${NODE_RANK}/${NNODES} master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) ==="
echo "    mode=${BENCH_MODE} routing=${ROUTING} warmups=${WARMUPS} tests=${TESTS}"
echo "    out_dir=${OUT_DIR} | log=${LOG_FILE}"

# shellcheck disable=SC2086
python3 -u "${SCRIPT_DIR}/bench_ep64_matrix.py" \
  --node-rank "${NODE_RANK}" \
  --num-nodes "${NNODES}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --mode "${BENCH_MODE}" \
  --routing "${ROUTING}" \
  --warmups "${WARMUPS}" \
  --tests "${TESTS}" \
  --out-dir "${OUT_DIR}" \
  ${EXTRA_ARGS:-} \
  "${PASSTHROUGH[@]}" 2>&1 | tee "${LOG_FILE}"

if [[ "${NODE_RANK}" == "0" ]] && [[ -f "${OUT_DIR}/ep64_matrix_summary.md" ]]; then
  echo ""
  echo "====================================================================="
  echo "DONE! 30-point matrix results on Node 0:"
  echo "  1) ${OUT_DIR}/ep64_matrix_summary.md"
  echo "  2) ${OUT_DIR}/ep64_matrix_results.csv"
  echo "  3) ${OUT_DIR}/ep64_matrix_results.json"
  echo "  4) ${LOG_FILE}"
  echo "====================================================================="
fi
