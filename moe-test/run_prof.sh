#!/usr/bin/env bash
set -euo pipefail

# Ascend PyTorch Profiler (torch_npu.profiler.profile) 8-node 64-card / 1-node 8-card
# pipeline collection script for TileLang Stage 4 GLM Mega-MoE (Opt 6F).
# Reference: https://www.hiascend.com/document/detail/zh/canncommercial/latest/devaids/Profiling/atlasprofiling_16_0033.html

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GLM_DIR="${GLM_DIR:-${REPO_ROOT}/mega_moe/glm-mega-moe}"

# 1. Source Ascend CANN / Driver environment (temporarily disable nounset for vendor set_env.sh)
set +u
if [[ -f /usr/local/Ascend/driver/bin/setenv.bash ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/driver/bin/setenv.bash 2>/dev/null || true
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for cand in /usr/local/Ascend/ascend-toolkit/latest/set_env.sh /usr/local/Ascend/cann/set_env.sh; do
        if [[ -f "$cand" ]]; then
            # shellcheck disable=SC1090
            source "$cand"
            break
        fi
    done
fi
set -u

# 2. Build PYTHONPATH (moe-test + glm-mega-moe + tilelang + DeepGEMM-Ascend)
export PYTHONPATH="${SCRIPT_DIR}:${GLM_DIR}:${PYTHONPATH:-}"
for cand in "${TILELANG_PATH:-}" /home/dyw/tilelang /root/tilelang "${HOME}/tilelang" /workspace/tilelang; do
    if [[ -n "$cand" && -d "$cand" && ":${PYTHONPATH}:" != *":${cand}:"* ]]; then
        export PYTHONPATH="${PYTHONPATH}:${cand}"
        break
    fi
done
for cand in "${DEEPGEMM_PATH:-}" /home/dyw/DeepGEMM-Ascend /root/DeepGEMM-Ascend "${HOME}/DeepGEMM-Ascend" /workspace/DeepGEMM-Ascend; do
    if [[ -n "$cand" && -d "$cand" && ":${PYTHONPATH}:" != *":${cand}:"* ]]; then
        export PYTHONPATH="${PYTHONPATH}:${cand}"
        break
    fi
done

export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR:-/tmp/tl_moe_test}"
mkdir -p "${TMPDIR}"

if [[ "${CLEAR_TL_CACHE:-1}" == "1" ]]; then
    rm -rf "${TILELANG_CACHE_DIR:-${HOME}/.tilelang/cache}"
fi

# 3. Distributed & Profiler Configuration
EP="${EP:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$((EP / NNODES))}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29502}"
URMA="${URMA:-$((NNODES > 1 ? 1 : 0))}"
CORES="${CORES:-32}"
TRACE="${TRACE:-1}"
ASCENDC="${ASCENDC:-1}"

# Ascend PyTorch Profiler settings (atlasprofiling_16_0033.html):
# - Write raw profiling data to LOCAL disk per node first (avoids shared-FS inflation in 8-node clusters)
# - Default PROF_ANALYSE=0 during active capture, followed by offline analyse() per node (POST_ANALYSE=1)
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
PROF_LOCAL_DIR="${PROF_LOCAL_DIR:-/tmp/tl_moe_prof_${RUN_TAG}/node_${NODE_RANK}}"
PROF_SHARED_DIR="${PROF_SHARED_DIR:-}"
PROF_LEVEL="${PROF_LEVEL:-Level1}"
PROF_AIC_METRICS="${PROF_AIC_METRICS:-PipeUtilization}"
PROF_EXPORT_TYPE="${PROF_EXPORT_TYPE:-both}"
PROF_WAIT="${PROF_WAIT:-1}"
PROF_WARMUP="${PROF_WARMUP:-2}"
PROF_ACTIVE="${PROF_ACTIVE:-3}"
PROF_REPEAT="${PROF_REPEAT:-1}"
PROF_ANALYSE="${PROF_ANALYSE:-0}"
POST_ANALYSE="${POST_ANALYSE:-1}"
PROF_RANKS="${PROF_RANKS:-all}"
PROF_MSTX="${PROF_MSTX:-1}"
PROF_BARRIER="${PROF_BARRIER:-1}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/last_prof_node${NODE_RANK}.log}"

mkdir -p "${PROF_LOCAL_DIR}"

echo "============================================================"
echo "[moe-test] GLM Mega-MoE Stage 4 + Ascend PyTorch Profiler"
echo "  EP=${EP} NNODES=${NNODES} NODE_RANK=${NODE_RANK} NPROC=${NPROC_PER_NODE}"
echo "  MASTER=${MASTER_ADDR}:${MASTER_PORT} URMA=${URMA} CORES=${CORES} TRACE=${TRACE} ASCENDC=${ASCENDC}"
echo "  PROF_LOCAL_DIR=${PROF_LOCAL_DIR}"
echo "  PROF_LEVEL=${PROF_LEVEL} AIC_METRICS=${PROF_AIC_METRICS} EXPORT=${PROF_EXPORT_TYPE}"
echo "  SCHEDULE=(wait=${PROF_WAIT}, warmup=${PROF_WARMUP}, active=${PROF_ACTIVE}, repeat=${PROF_REPEAT})"
echo "  PROF_RANKS=${PROF_RANKS} MSTX=${PROF_MSTX} INLINE_ANALYSE=${PROF_ANALYSE} POST_ANALYSE=${POST_ANALYSE}"
echo "  LOG_FILE=${LOG_FILE}"
echo "============================================================"

torchrun \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${SCRIPT_DIR}/bench_fast_trace.py" \
    --ep "${EP}" \
    --urma "${URMA}" \
    --cores "${CORES}" \
    --trace "${TRACE}" \
    --ascendc "${ASCENDC}" \
    --torch-prof-dir "${PROF_LOCAL_DIR}" \
    --prof-level "${PROF_LEVEL}" \
    --prof-aic-metrics "${PROF_AIC_METRICS}" \
    --prof-export-type "${PROF_EXPORT_TYPE}" \
    --prof-wait "${PROF_WAIT}" \
    --prof-warmup "${PROF_WARMUP}" \
    --prof-active "${PROF_ACTIVE}" \
    --prof-repeat "${PROF_REPEAT}" \
    --prof-analyse "${PROF_ANALYSE}" \
    --prof-ranks "${PROF_RANKS}" \
    --prof-mstx "${PROF_MSTX}" \
    --prof-barrier "${PROF_BARRIER}" \
    "$@" 2>&1 | tee "${LOG_FILE}"

# 4. Offline parse on local disk (recommended for 8-node 64-card clusters to avoid runtime inflation)
if [[ "${PROF_ANALYSE}" == "0" && "${POST_ANALYSE}" == "1" ]]; then
    echo "[moe-test] Running offline torch_npu.profiler.profiler.analyse('${PROF_LOCAL_DIR}') ..."
    python3 - "${PROF_LOCAL_DIR}" <<'PY'
import sys
import torch
import torch_npu

prof_dir = sys.argv[1]
torch_npu.profiler.profiler.analyse(prof_dir)
print(f"[moe-test] Offline analyse completed: {prof_dir}")
PY
fi

# 5. Optionally copy parsed per-node results into a unified shared directory for MindStudio Insight
FINAL_DIR="${PROF_LOCAL_DIR}"
if [[ -n "${PROF_SHARED_DIR}" ]]; then
    mkdir -p "${PROF_SHARED_DIR}"
    echo "[moe-test] Copying parsed profiling data to shared dir: ${PROF_SHARED_DIR}/node_${NODE_RANK}"
    cp -r "${PROF_LOCAL_DIR}" "${PROF_SHARED_DIR}/"
    FINAL_DIR="${PROF_SHARED_DIR}/node_${NODE_RANK}"
fi

echo "============================================================"
echo "[moe-test] Profiling artifacts ready at: ${FINAL_DIR}"
find "${PROF_LOCAL_DIR}" -maxdepth 3 \( -name "trace_view.json" -o -name "kernel_details.csv" -o -name "ascend_pytorch_profiler_*.db" \) 2>/dev/null | head -n 20 || true
echo "============================================================"
echo "Tip: Open ${PROF_SHARED_DIR:-${PROF_LOCAL_DIR}} in MindStudio Insight (Cluster Timeline / Communication),"
echo "     or run: msprof-analyze cluster -d ${PROF_SHARED_DIR:-${PROF_LOCAL_DIR}} --mode all"
