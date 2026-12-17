#!/usr/bin/env bash
set -euo pipefail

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

# Clear TileLang JIT cache so header edits in mega_moe_stage4_comm.hpp always take effect
if [[ "${CLEAR_TL_CACHE:-1}" == "1" ]]; then
    rm -rf "${TILELANG_CACHE_DIR:-${HOME}/.tilelang/cache}"
fi

# 3. Distributed & Benchmark Configuration (defaults to 1-node EP=8, 32 cores, MTE)
EP="${EP:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$((EP / NNODES))}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29501}"
URMA="${URMA:-$((NNODES > 1 ? 1 : 0))}"
CORES="${CORES:-32}"
TRACE="${TRACE:-1}"
ASCENDC="${ASCENDC:-1}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/last_run.log}"

echo "============================================================"
echo "[moe-test] GLM Mega-MoE Stage 4 (Opt 6F) Benchmark"
echo "  EP=${EP} NNODES=${NNODES} NODE_RANK=${NODE_RANK} NPROC=${NPROC_PER_NODE}"
echo "  MASTER=${MASTER_ADDR}:${MASTER_PORT} URMA=${URMA} CORES=${CORES} TRACE=${TRACE} ASCENDC=${ASCENDC}"
echo "  GLM_DIR=${GLM_DIR}"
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
    "$@" 2>&1 | tee "${LOG_FILE}"
